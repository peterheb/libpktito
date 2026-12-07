"""Cohere Transcribe 2's checkpoint and Silero's silero_vad.onnx to one .pkf.

    pktito-tools cohere cohere-transcribe-2.0-nano/ silero_vad.onnx out.pkf

The directory is the HuggingFace repository's: model.safetensors (bfloat16,
under the names of Cohere's own training code, which transformers' loader
renames), config.json, processor_config.json and tokenizer.json. This reads
them with numpy alone and lays the numbers out as core/pkf.h's "cohere-asr"
says (docs/COHERE.md):

  - a matrix is PK_Q8, int8 with a float32 scale a row, or with --f32 its
    class float32 in pk_k_gemm_f32's panels, or with "2:class" two int8
    planes, the second the first's rounding error (about 14 bits a weight
    through the same kernel). Which of them a release holds is a
    measurement, tools/cohere_quantcheck.py's;
  - the folds are exact in float64 and rounded once: the convolution
    module's BatchNorm into its depthwise convolution, and the Conformer's
    0.5 on each feed-forward into its last matrix and bias;
  - the features are NeMo's, the ones Parakeet's file carries, so the
    filterbank and window are the checkpoint's own tensors.

The alignment heads (word times) are not in the file yet: aux_ctc.* is left
out and named in the log.
"""
import datetime
import json
import os
import time

import numpy as np

from . import __version__, pkf, safetensors, silero
from .convert import front_matter, git_sha, revision, sha256_file

ARCH = "cohere-asr"

# The classes --f32 names, and the matrices of each
CLASSES = (
    "sub",  # the subsampling's pointwise convolutions and its projection
    "ff",  # the encoder's feed-forwards
    "att",  # the encoder's q, k, v
    "atto",  # the encoder's attention output
    "conv",  # the convolution module's pointwise convolutions
    "bridge",  # the encoder's output to the decoder's width
    "self",  # the decoder's self-attention
    "cross",  # the decoder's cross-attention
    "mlp",  # the decoder's feed-forward
    "head",  # the output head, the embedding's matrix as a product
    "embed",  # the embedding's rows as the decoder reads them
)

BN_EPS = 1e-5  # torch.nn.BatchNorm1d's default, which the checkpoint keeps


def panels_f32(m):
    """A matrix [rows][cols] in pk_k_gemm_f32's panels: W(k, r) at
    ((r / 16) cols + k) 16 + r % 16."""
    rows, cols = m.shape
    assert rows % 16 == 0
    p = np.asarray(m, np.float32).reshape(rows // 16, 16, cols).transpose(0, 2, 1)
    return np.ascontiguousarray(p).reshape(rows, cols)


class Layout:
    """core/pkf.h's tensors, in file order."""

    def __init__(self, f32=()):
        self.out = []
        self.mode = {}
        for c in f32:
            two = c.startswith("2:")
            c = c[2:] if two else c
            if c not in CLASSES:
                raise ValueError("--f32: %r is none of %s" % (c, ", ".join(CLASSES)))
            self.mode[c] = "2" if two else "f"

    def f32(self, name, arr):
        arr = np.asarray(arr, np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("%s is not finite" % name)
        self.out.append((name, pkf.F32, arr.shape, arr))

    def q8(self, name, m):
        q, s = pkf.quantize_q8(m)
        self.out.append((name, pkf.Q8, q.shape, q))
        self.out.append((name + ".scale", pkf.F32, s.shape, s))

    def mat(self, name, m, cls):
        """A matrix of class cls as the file holds it"""
        m = np.asarray(m, np.float64)
        mode = self.mode.get(cls)
        if mode == "f":
            self.out.append((name, pkf.F32, m.shape, panels_f32(m)))
            return
        self.q8(name, m)
        if mode == "2":
            q, s = self.out[-2][3], self.out[-1][3]
            self.q8(name + ".lo", m - pkf.dequantize_q8(q, s).astype(np.float64))


def pieces(tok):
    """The tokenizer's pieces by id, and each one's type: a byte piece
    "<0xNN>" is PIECE_BYTE, a token transformers adds (the prompt's) a
    control piece, which writes nothing."""
    vocab = tok["model"]["vocab"]
    out = [None] * len(vocab)
    for t, i in vocab.items():
        out[i] = t
    if None in out:
        raise ValueError("the tokenizer's ids are not 0 .. n-1")
    types = [1] * len(out)
    for a in tok["added_tokens"]:
        if out[a["id"]] != a["content"]:
            raise ValueError("added token %r is not piece %d" % (a["content"], a["id"]))
        types[a["id"]] = 2 if a["content"] == "<unk>" else 3
    for i, t in enumerate(out):
        if len(t) == 6 and t.startswith("<0x") and t.endswith(">") and types[i] == 1:
            int(t[3:5], 16)
            types[i] = 6
    return out, types


def convert(src, vad_src, dst, f32=(), log=print):
    t0 = time.time()
    ck = safetensors.Checkpoint(src)
    with open(os.path.join(src, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    with open(os.path.join(src, "processor_config.json"), encoding="utf-8") as f:
        fe = json.load(f)["feature_extractor"]
    with open(os.path.join(src, "tokenizer.json"), encoding="utf-8") as f:
        tok = json.load(f)
    with open(os.path.join(src, "generation_config.json"), encoding="utf-8") as f:
        gen = json.load(f)
    ec, dc = cfg["encoder_config"], cfg["decoder_config"]
    used = set()

    def g(name):
        used.add(name)
        return ck.get(name).astype(np.float64)

    D, F, C, M = (
        ec["hidden_size"],
        ec["intermediate_size"],
        ec["subsampling_conv_channels"],
        ec["num_mel_bins"],
    )
    K, EH = ec["conv_kernel_size"], ec["num_attention_heads"]
    H, P, HD = dc["hidden_size"], dc["intermediate_size"], dc["head_dim"]
    QH, KH, V = dc["num_attention_heads"], dc["num_key_value_heads"], dc["vocab_size"]
    N = fe["n_fft"]
    if ec["subsampling_factor"] != 8 or ec["subsampling_conv_kernel_size"] != 3:
        raise ValueError("a subsampling other than three 3x3 stride-2 stages")
    if ec["hidden_act"] != "silu" or ec.get("subsampling_act", "silu") != "silu":
        raise ValueError("an activation other than SiLU")
    if not ec["qk_norm"] or ec["feed_forward_residual_scale"] != 0.5:
        raise ValueError("an encoder block this does not fold")
    if ec["rope_parameters"]["rope_type"] != "default":
        raise ValueError("a RoPE other than the default")
    if not cfg["tie_word_embeddings"]:
        raise ValueError("an output head that is not the embedding")

    L = Layout(f32)
    k = np.arange(N // 2)
    L.f32("mel.fb", g("preprocessor.featurizer.fb")[0])
    L.f32("mel.window", g("preprocessor.featurizer.window"))
    L.f32("mel.fft.cos", np.cos(2 * np.pi * k / N))
    L.f32("mel.fft.sin", np.sin(2 * np.pi * k / N))

    # the subsampling: conv.0 from one channel, then (depthwise, pointwise)
    # at conv.2/3 and conv.5/6, the activations between having no weights
    pre = "encoder.pre_encode."
    L.f32("sub.conv0.w", g(pre + "conv.0.weight").reshape(C, 9))
    L.f32("sub.conv0.b", g(pre + "conv.0.bias"))
    for i, (dw, pw) in enumerate(((2, 3), (5, 6)), 1):
        L.f32("sub.dw%d.w" % i, g(pre + "conv.%d.weight" % dw).reshape(C, 9))
        L.f32("sub.dw%d.b" % i, g(pre + "conv.%d.bias" % dw))
        L.mat("sub.pw%d.w" % i, g(pre + "conv.%d.weight" % pw).reshape(C, C), "sub")
        L.f32("sub.pw%d.b" % i, g(pre + "conv.%d.bias" % pw))
    # the checkpoint's column c*Fq + f, Fq = M/8 frequencies, becomes f*C + c:
    # pktito keeps the subsampling's activations channel-last
    Fq = M // 8
    w = g(pre + "out.weight").reshape(D, C, Fq).transpose(0, 2, 1).reshape(D, Fq * C)
    L.mat("sub.out.w", w, "sub")
    L.f32("sub.out.b", g(pre + "out.bias"))

    def rope(dim, theta):
        # theta ** (-2i / dim), rounded once from float64: what core/model.c
        # holds the file to. torch forms it in float32, a few ulp from this
        # in places (element 26 of the encoder's 48 is 3), which moves an
        # angle by less than a float32's rounding of the angle itself.
        return (float(theta) ** (-np.arange(0, dim, 2, dtype=np.float64) / dim)).astype(np.float32)

    L.f32("enc.rope", rope(D // EH, ec["rope_parameters"]["rope_theta"]))
    for i in range(ec["num_hidden_layers"]):
        p, o = "encoder.layers.%d." % i, "l%d." % i
        for ff, src_ff in (("ff1", "feed_forward1"), ("ff2", "feed_forward2")):
            L.f32(o + ff + ".norm", g(p + "norm_" + src_ff + ".weight"))
            for part, scale in (("gate", 1.0), ("up", 1.0), ("down", 0.5)):
                L.mat(o + ff + "." + part, scale * g(p + src_ff + "." + part + "_proj.weight"), "ff")
                L.f32(o + ff + "." + part + ".b", scale * g(p + src_ff + "." + part + "_proj.bias"))
        L.f32(o + "att.norm", g(p + "norm_self_att.weight"))
        for part in "qkv":
            L.mat(o + "att." + part, g(p + "self_attn.linear_" + part + ".weight"), "att")
        L.f32(o + "att.qn", g(p + "self_attn.q_norm.weight"))
        L.f32(o + "att.kn", g(p + "self_attn.k_norm.weight"))
        L.mat(o + "att.o", g(p + "self_attn.linear_out.weight"), "atto")
        L.f32(o + "att.o.b", g(p + "self_attn.linear_out.bias"))
        L.f32(o + "conv.norm", g(p + "norm_conv.weight"))
        L.mat(o + "conv.pw1", g(p + "conv.pointwise_conv1.weight")[:, :, 0], "conv")
        L.f32(o + "conv.pw1.b", g(p + "conv.pointwise_conv1.bias"))
        # BatchNorm (inference) after the depthwise convolution, folded in:
        # y = (conv(x) + b - mean) * gamma / sqrt(var + eps) + beta
        bn = p + "conv.batch_norm."
        a = g(bn + "weight") / np.sqrt(g(bn + "running_var") + BN_EPS)
        L.f32(o + "conv.dw", g(p + "conv.depthwise_conv.weight")[:, 0, :] * a[:, None])
        L.f32(
            o + "conv.dw.b",
            (g(p + "conv.depthwise_conv.bias") - g(bn + "running_mean")) * a + g(bn + "bias"),
        )
        used.add(bn + "num_batches_tracked")
        L.mat(o + "conv.pw2", g(p + "conv.pointwise_conv2.weight")[:, :, 0], "conv")
        L.f32(o + "conv.pw2.b", g(p + "conv.pointwise_conv2.bias"))
    L.f32("enc.norm", g("encoder.final_norm.weight"))

    dec = "transf_decoder._decoder."
    L.mat("bridge", g(dec + "encoder_bridge.weight"), "bridge")
    emb = g(dec + "embedding.token_embedding.weight")
    if emb.shape != (V, H) or V % 16:
        raise ValueError("an embedding of %s" % (emb.shape,))
    if L.mode.get("embed") == "f":
        L.f32("dec.embed", emb)
    else:
        L.q8("dec.embed", emb)
    if L.mode.get("head") or L.mode.get("embed") == "f":
        # the head as a matrix of its own where it is not dec.embed's int8
        L.mode.setdefault("head", "f")
        L.mat("dec.head", emb, "head")
    L.f32("dec.rope", rope(HD, dc["rope_parameters"]["rope_theta"]))
    for i in range(dc["num_hidden_layers"]):
        p, o = dec + "layers.%d." % i, "dec.l%d." % i
        for att, src_att, norm, cls in (
            ("self", "self_attention", "self_norm", "self"),
            ("cross", "cross_attention", "cross_norm", "cross"),
        ):
            L.f32(o + att + ".norm", g(p + norm + ".weight"))
            for part in "qkvo":
                L.mat(o + att + "." + part, g(p + src_att + "." + part + "_proj.weight"), cls)
            L.f32(o + att + ".qn", g(p + src_att + ".q_norm.weight"))
            L.f32(o + att + ".kn", g(p + src_att + ".k_norm.weight"))
        L.f32(o + "mlp.norm", g(p + "ffn_norm.weight"))
        for part in ("gate", "up", "down"):
            L.mat(o + "mlp." + part, g(p + "ffn." + part + "_proj.weight"), "mlp")
    L.f32("dec.norm", g(dec + "final_norm.weight"))

    left = sorted(n for n in ck.names() if n not in used)
    if any(not n.startswith("aux_ctc.") for n in left):
        raise ValueError(
            "tensors this does not know: %s"
            % ", ".join(n for n in left if not n.startswith("aux_ctc."))
        )
    log("  read %s: %d tensors" % (src, len(used)))
    log("  left out, the alignment heads: %d tensors of aux_ctc.*" % len(left))

    tensors = L.out
    vad, vad_sha = silero.tensors(vad_src)
    tensors += [(n, pkf.F32, arr.shape, arr) for n, arr in vad]

    pcs, types = pieces(tok)
    if len(pcs) != V:
        raise ValueError("the tokenizer has %d pieces and the decoder %d" % (len(pcs), V))
    ids = {t: i for i, t in enumerate(pcs)}
    params = [
        ("sample_rate", fe["sampling_rate"]),
        ("n_fft", N),
        ("win_length", fe["win_length"]),
        ("hop_length", fe["hop_length"]),
        ("n_mels", M),
        ("preemph", float(fe["preemphasis"])),
        ("log_guard", float(2**-24)),  # LOG_ZERO_GUARD_VALUE
        ("norm_eps", 1e-5),  # EPSILON
        ("n_layers", ec["num_hidden_layers"]),
        ("d_model", D),
        ("n_heads", EH),
        ("ff_dim", F),
        ("conv_kernel", K),
        ("sub_channels", C),
        ("rms_eps", float(ec["rms_norm_eps"])),
        ("rope_theta", float(ec["rope_parameters"]["rope_theta"])),
        ("vocab", V),
        ("dec_layers", dc["num_hidden_layers"]),
        ("dec_hidden", H),
        ("dec_mlp", P),
        ("dec_heads", QH),
        ("dec_kv_heads", KH),
        ("dec_head_dim", HD),
        ("dec_rms_eps", float(dc["rms_norm_eps"])),
        ("dec_rope_theta", float(dc["rope_parameters"]["rope_theta"])),
        ("max_tokens", gen["max_length"]),
        ("tok_start", cfg["decoder_start_token_id"]),
        ("tok_eos", cfg["eos_token_id"]),
        ("tok_context", ids["<|startofcontext|>"]),
        ("tok_transcript", ids["<|startoftranscript|>"]),
        ("tok_pnc", ids["<|pnc|>"]),
        ("tok_verbatim", ids["<|verbatim|>"]),
        ("tok_clean", ids["<|clean|>"]),
        ("tok_unklang", ids["<|unklang|>"]),
    ]

    # the directory is the repository's clone, under its name
    repo = "CohereLabs/" + os.path.basename(os.path.normpath(os.path.abspath(src)))
    if not repo.startswith("CohereLabs/cohere-transcribe-"):
        raise ValueError("%s: name the directory as the repository, cohere-transcribe-2.0-nano" % src)
    name = repo.split("/")[1]
    card = os.path.join(src, "README.md")
    fm = front_matter(card)
    weights = os.path.join(src, "model.safetensors")
    n_params = sum(int(np.prod(ck.shape(n))) for n in used if "num_batches" not in n)
    meta = {
        "family": "Cohere Transcribe",
        "params": "%.0fM" % (n_params / 1e6),
        "source": repo,
        "source_file": "model.safetensors",
    }
    rev = revision(weights)
    if rev:
        meta["revision"] = rev
    meta["source_sha256"] = sha256_file(weights)
    meta["card"] = "https://huggingface.co/" + repo
    meta["license"] = fm.get("license", "apache-2.0")
    meta["credit"] = "Cohere"
    meta["notice"] = (
        "%s by Cohere and Cohere Labs, https://huggingface.co/%s, licensed "
        "Apache-2.0 (www.apache.org/licenses/LICENSE-2.0). This file holds its "
        "weights rounded to int8 and rearranged by pktito-tools, a change to "
        "the original under section 4(b) of that licence." % (name, repo)
    )
    meta["languages"] = ",".join(
        json.load(open(os.path.join(src, "processor_config.json"), encoding="utf-8"))[
            "prompt_slots"
        ]["language"]["values"]
    )
    meta["vad"] = (
        "Silero VAD (github.com/snakers4/silero-vad), MIT, Copyright (c) 2020-present Silero Team"
    )
    meta["vad_source_file"] = os.path.basename(vad_src)
    meta["vad_sha256"] = vad_sha
    kept = ", ".join("%s %s" % (c, "float32" if m == "f" else "two planes") for c, m in L.mode.items())
    meta["recipe"] = "cohere: matrices q8 (int8, a scale a row)%s; activations int8 in blocks of 32" % (
        "; " + kept if kept else ""
    )
    sha = git_sha()
    meta["converter"] = "pktito-tools %s%s" % (__version__, " " + sha if sha else "")
    meta["converted"] = datetime.date.today().isoformat()

    vocab = pkf.vocab_blob(pcs, types, "")
    size = pkf.write(dst, ARCH, name, params, tensors, vocab, meta)
    log("  wrote %s: %d tensors, %.1f MB, in %.0f s" % (dst, len(tensors), size / 1e6, time.time() - t0))
    return dst
