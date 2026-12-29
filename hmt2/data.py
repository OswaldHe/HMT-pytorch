"""Training / validation data for the HMT-vs-baseline comparison.

One fixed, pre-tokenised mixture per tokenizer, so that the baseline and every HMT variant see *exactly* the same
samples in the same order:
  * longalign : zai-org/LongAlign-10k (English subset), loss on the answer only, prompt middle-truncated to max_len
  * synth     : synthetic key-value retrieval over PG19 haystacks (templates/keys/values deliberately different from
                RULER's), loss on the answer only; the evidence token position is stored (recall supervision)
  * pg19      : random max_len-token windows of PG19 books, loss on every token

  python -m hmt2.data --tokenizer Qwen/Qwen3.5-0.8B-Base --max_len 16384 --n_train 12000
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import random
import re
import string

import numpy as np

WORK = os.environ.get("HMT_WORK", "/home/oswaldhe/hmt_work")
HF = os.environ.get("HF_HOME", os.path.join(WORK, "hf_cache"))

FIRST = ["Alice", "Bruno", "Chen", "Divya", "Elena", "Farid", "Grace", "Hiro", "Ines", "Jonas", "Kofi", "Lena", "Mateo",
         "Nadia", "Oscar", "Priya", "Quentin", "Rosa", "Sven", "Tara", "Umar", "Vera", "Wei", "Ximena", "Yusuf", "Zoe",
         "Amara", "Bjorn", "Carmen", "Dmitri", "Esme", "Felix", "Gita", "Hassan", "Ivy", "Jun", "Kira", "Luca", "Mina"]
LAST = ["Moreno", "Okafor", "Lindqvist", "Tanaka", "Haddad", "Novak", "Schmidt", "Rossi", "Kowalski", "Fernandes",
        "Ivanova", "Nakamura", "Osei", "Petrov", "Quinn", "Rahman", "Silva", "Takahashi", "Underwood", "Varga", "Wright",
        "Yilmaz", "Zhang", "Abbott", "Bauer", "Castillo", "Dubois", "Eriksen", "Fischer", "Gallagher", "Horvat"]
PLACES = ["Valparaiso", "Tromso", "Windhoek", "Cusco", "Tbilisi", "Hobart", "Ushuaia", "Kyoto", "Lagos", "Bergen",
          "Quito", "Riga", "Darwin", "Muscat", "Accra", "Galway", "Perth", "Leon", "Graz", "Split", "Bruges", "Zermatt"]
THINGS = ["blue lantern", "copper kettle", "silent harbor", "northern orchard", "glass violin", "amber compass",
          "velvet hourglass", "iron lighthouse", "paper falcon", "marble staircase", "crimson atlas", "jade telescope"]
ATTRS = [("secret code", "The secret code for {k} is {v}."),
         ("access number", "Remember: the access number of {k} is {v}."),
         ("locker combination", "The locker combination belonging to {k} is {v}."),
         ("passcode", "Note that the passcode associated with {k} is {v}."),
         ("registration ID", "For the record, {k} has the registration ID {v}."),
         ("vault key", "The vault key assigned to {k} is {v}.")]
WORDS = ["river", "maple", "falcon", "ember", "quartz", "willow", "harbor", "cobalt", "saffron", "thistle", "granite",
         "meadow", "lantern", "orchid", "pepper", "summit", "tundra", "velvet", "walnut", "zephyr", "beacon", "canyon"]


def rand_key(rng):
    t = rng.random()
    if t < 0.45:
        return f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    if t < 0.7:
        return f"the office in {rng.choice(PLACES)}"
    if t < 0.9:
        return f"the {rng.choice(THINGS)}"
    return "project " + "".join(rng.choice(string.ascii_uppercase) for _ in range(2)) + str(rng.randint(10, 99))


def rand_value(rng):
    t = rng.random()
    if t < 0.4:
        nd = rng.randint(4, 9)
        return str(rng.randint(10 ** (nd - 1), 10 ** nd - 1))
    if t < 0.6:
        return f"{rng.choice(WORDS)}-{rng.choice(WORDS)}-{rng.randint(10, 99)}"
    if t < 0.8:
        a = "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(4))
        b = "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(4))
        return f"{a}-{b}"
    return "".join(rng.choice("0123456789abcdef") for _ in range(rng.choice([8, 12, 16])))


# ----------------------------------------------------------------------------------------------
class PG19:
    def __init__(self, split="train", max_books=None):
        import pyarrow.parquet as pq
        files = sorted(glob.glob(os.path.join(HF, "hub/datasets--emozilla--pg19/snapshots/*/data", f"{split}-*.parquet")))
        texts = []
        for f in files:
            texts += pq.read_table(f, columns=["text"]).column("text").to_pylist()
            if max_books and len(texts) >= max_books:
                break
        self.texts = texts[:max_books] if max_books else texts


def tok_ids(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


class Builder:
    def __init__(self, tokenizer, max_len, seed=0, prefix=None):
        self.tok = tokenizer
        self.max_len = max_len
        self.rng = random.Random(seed)
        self.eos = tokenizer.eos_token_id
        self.bos = list(prefix) if prefix is not None else []

    def sample(self, prompt_ids, answer_ids, typ, evidence=None):
        ids = self.bos + prompt_ids + answer_ids + [self.eos]
        P = len(self.bos) + len(prompt_ids)
        return {"ids": np.array(ids, dtype=np.int32), "prompt_len": P, "type": typ,
                "evidence": None if evidence is None else [e + len(self.bos) for e in evidence]}

    # --- LongAlign ---
    def longalign(self, rows):
        out = []
        for r in rows:
            user, ans = r["messages"][0]["content"], r["messages"][1]["content"]
            if len(re.findall(r"[\u4e00-\u9fff]", user[:3000])) > 30:
                continue
            p = tok_ids(self.tok, user.strip())
            tail = tok_ids(self.tok, "\n\nAnswer:")
            a = tok_ids(self.tok, " " + ans.strip())[:1024]
            budget = self.max_len - len(a) - len(tail) - 2 - len(self.bos)
            if budget < 512:
                continue
            if len(p) > budget:
                h = budget // 2
                p = p[:h] + p[-(budget - h):]
            out.append(self.sample(p + tail, a, "longalign"))
        return out

    # --- synthetic retrieval ---
    def haystack(self, books, n_tok):
        rng = self.rng
        pieces, total = [], 0
        while total < n_tok:
            b = books[rng.randrange(len(books))]
            if len(b) < 2000:
                continue
            st = rng.randrange(0, max(1, len(b) - 60000))
            seg = b[st:st + 60000]
            ids = tok_ids(self.tok, seg)
            need = n_tok - total
            pieces.append(ids[:need])
            total += len(pieces[-1])
        return [i for p in pieces for i in p]

    def synth(self, books, n_ctx):
        rng = self.rng
        attr, tmpl = rng.choice(ATTRS)
        dense = rng.random() < 0.2
        n_needles = rng.choice([1, 1, 2, 4, 8]) if not dense else 1
        keys = []
        while len(keys) < n_needles:
            k = rand_key(rng)
            if k not in keys:
                keys.append(k)
        vals = [rand_value(rng) for _ in keys]
        needles = [tok_ids(self.tok, " " + tmpl.format(k=k, v=v) + " ") for k, v in zip(keys, vals)]
        intro = tok_ids(self.tok, "Read the following text carefully. A few facts are hidden in it and you will be asked about one of them.\n\n")
        n_q = 2 if (n_needles >= 4 and rng.random() < 0.3) else 1
        q_idx = rng.sample(range(n_needles), n_q)
        if n_q == 1:
            qtxt = f"\n\nQuestion: What is the {attr} for {keys[q_idx[0]]}?\nAnswer:"
            ans = " " + vals[q_idx[0]]
        else:
            qtxt = f"\n\nQuestion: What are the {attr}s for {keys[q_idx[0]]} and {keys[q_idx[1]]}?\nAnswer:"
            ans = f" {vals[q_idx[0]]} and {vals[q_idx[1]]}"
        q = tok_ids(self.tok, qtxt)
        a = tok_ids(self.tok, ans)
        if dense:
            # haystack made of distractor facts of the same form
            body = []
            while len(body) < n_ctx:
                body += tok_ids(self.tok, " " + tmpl.format(k=rand_key(rng), v=rand_value(rng)))
            body = body[:n_ctx]
            # cut at a sentence boundary-ish: fine for training
        else:
            body = self.haystack(books, n_ctx)
        # insert needles at random depths (sorted)
        pos = sorted(rng.randrange(0, len(body) + 1) for _ in needles)
        ctx, ev, last = [], {}, 0
        for j, (p, nd) in enumerate(zip(pos, needles)):
            ctx += body[last:p]
            ev[j] = len(intro) + len(ctx)
            ctx += nd
            last = p
        ctx += body[last:]
        prompt = intro + ctx + q
        evidence = [ev[i] for i in q_idx]
        return self.sample(prompt, a, "synth", evidence)

    # --- PG19 LM windows ---
    def pg19(self, books, n):
        rng = self.rng
        out = []
        while len(out) < n:
            b = books[rng.randrange(len(books))]
            if len(b) < self.max_len * 6:
                continue
            st = rng.randrange(0, len(b) - self.max_len * 5)
            ids = tok_ids(self.tok, b[st:st + self.max_len * 6])
            if len(ids) < self.max_len:
                continue
            ids = (self.bos + ids)[:self.max_len]
            out.append({"ids": np.array(ids, dtype=np.int32), "prompt_len": len(ids), "type": "pg19", "evidence": None})
        return out


def build(args):
    from transformers import AutoTokenizer
    from hmt2.backbone import doc_prefix
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    prefix = doc_prefix(args.tokenizer, tok)
    print("doc prefix", prefix, flush=True)
    out_dir = os.path.join(WORK, "data/train", args.tokenizer.replace("/", "__") + f"_L{args.max_len}")
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    b = Builder(tok, args.max_len, seed=args.seed, prefix=prefix)

    la_file = glob.glob(os.path.join(HF, "hub/datasets--zai-org--LongAlign-10k/snapshots/*/long.jsonl"))[0]
    la_rows = [json.loads(l) for l in open(la_file)]
    rng.shuffle(la_rows)
    pg_train = PG19("train").texts
    pg_val = PG19("validation").texts
    print(f"pg19 train books {len(pg_train)} val {len(pg_val)}", flush=True)

    n_la = int(args.n_train * args.frac_longalign)
    n_syn = int(args.n_train * args.frac_synth)
    n_pg = args.n_train - n_la - n_syn
    la_val_rows, la_train_rows = la_rows[:120], la_rows[120:]
    la = b.longalign(la_train_rows)[:n_la]
    print(f"longalign train {len(la)}", flush=True)
    syn = []
    for i in range(n_syn):
        n_ctx = rng.randint(1500, args.max_len - 200)
        syn.append(b.synth(pg_train, n_ctx))
        if i % 500 == 0:
            print(f"synth {i}/{n_syn}", flush=True)
    pg = b.pg19(pg_train, n_pg)
    print(f"pg19 windows {len(pg)}", flush=True)
    train = la + syn + pg
    rng.shuffle(train)
    with open(os.path.join(out_dir, "train.pkl"), "wb") as f:
        pickle.dump(train, f)

    # validation sets (also at lengths beyond the training length)
    val = {}
    vb = Builder(tok, args.max_len, seed=args.seed + 1, prefix=prefix)
    val["longalign"] = vb.longalign(la_val_rows)[:48]
    for L in [8192, 16384, 32768]:
        vb2 = Builder(tok, L, seed=args.seed + L, prefix=prefix)
        val[f"synth_{L // 1024}k"] = [vb2.synth(pg_val, L - 200) for _ in range(48)]
        val[f"pg19_{L // 1024}k"] = vb2.pg19(pg_val, 24)
    with open(os.path.join(out_dir, "val.pkl"), "wb") as f:
        pickle.dump(val, f)
    lens = np.array([len(s["ids"]) for s in train])
    stats = {"n": len(train), "tokens": int(lens.sum()), "mean_len": float(lens.mean()),
             "types": {t: sum(1 for s in train if s["type"] == t) for t in ["longalign", "synth", "pg19"]},
             "val": {k: len(v) for k, v in val.items()}}
    json.dump(stats, open(os.path.join(out_dir, "stats.json"), "w"), indent=1)
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--max_len", type=int, default=16384)
    p.add_argument("--n_train", type=int, default=12000)
    p.add_argument("--frac_longalign", type=float, default=0.4)
    p.add_argument("--frac_synth", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=1234)
    build(p.parse_args())
