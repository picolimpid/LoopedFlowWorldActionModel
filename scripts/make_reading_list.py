"""Write docs/READING_LIST.md: every candidate paper from the scouting pass, grouped by direction, with how far it was read.

usage: python3 scripts/make_reading_list.py
Reads lit/candidates.json and the notes under lit/notes/. "note" = a reading note exists; "abstract" = screened from
the abstract only (the one-line remark is the scout's, unverified against the full text).
"""
import glob, json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TITLES = {
    "wam_efficiency": "Adaptive and efficient inference in world action models",
    "wam_core": "World action models: architectures and where the loops are",
    "looped_transformers": "Looped (weight-tied) transformers and halting",
    "early_exit_kv": "Early exit, key/value reuse and speculative decoding",
    "diffusion_caching": "Diffusion and flow step reduction and caching",
    "judges_routers": "Judges, routers and decision models as compute controllers",
    "weight_editing": "Gradient-free weight rewrites",
    "robot_benchmarks": "Robot benchmarks with heterogeneous difficulty",
    "driving": "Driving: long-tail benchmarks and adaptive planners",
}


def cid(i):
    m = re.search(r"(\d{4}\.\d{4,5})", str(i or ""))
    return m.group(1) if m else str(i or "").strip()


def main():
    cand = json.load(open(os.path.join(ROOT, "lit/candidates.json")))
    notes, drafts = {}, set()
    for md in glob.glob(os.path.join(ROOT, "lit/notes/*/*.md")):
        i = cid(os.path.basename(md)[:-3])
        sub = os.path.basename(os.path.dirname(md))
        if i in notes and sub not in ("anchor", "lead"):
            continue
        notes[i] = os.path.relpath(md, os.path.join(ROOT, "docs"))
        # a note without its .json card comes from an interrupted run and was not finished
        if sub not in ("anchor", "lead") and not os.path.exists(md[:-3] + ".json"):
            drafts.add(i)
    best = {}
    for d, recs in cand["perDirection"].items():
        for p in recs:
            i = cid(p.get("id"))
            ms = sorted(p.get("mentions", []), key=lambda m: m.get("priority", 3))
            rel = (ms[0].get("relevance", "") if ms else "").replace("|", "/").replace("\n", " ")
            cur = best.get(i)
            pr = p.get("priority", 3)
            if cur is None or pr < cur["priority"]:
                best[i] = dict(id=i, dir=d, title=p.get("title", ""), venue=p.get("venue", ""), priority=pr,
                               peer=bool(p.get("peer_reviewed")), rel=rel)
    # papers with a note that the scouting pass did not list (found later)
    extra_dir = {"2610.05538": "looped_transformers", "2610.35010": "judges_routers"}
    for i, rel in notes.items():
        if i in best:
            continue
        sub = rel.split("/")[-2]
        first = open(os.path.join(ROOT, "docs", rel)).readline().lstrip("# ").strip()
        best[i] = dict(id=i, dir=extra_dir.get(i, sub if sub in TITLES else "wam_efficiency"), title=re.sub(r"\s*\(\d{4}\.\d{4,5}\)\s*$", "", first),
                       venue="", priority=1, peer=False, rel="Found after the scouting pass; see the note.")
    out = ["# Reading list", "",
           "All %d candidate papers from the scouting pass of 2026-12-09, grouped by direction." % len(best),
           "\"Read\" says how far each was read: **note** = a reading note exists (linked); **draft note** = a note from an interrupted run, not finished or checked; **abstract** = screened from",
           "the abstract only, and the remark is the scout's own, not checked against the full text. Venues are as the",
           "scouts found them (arXiv comment, venue lists); \"preprint\" means no venue was confirmed.", ""]
    n_note = 0
    for d, title in TITLES.items():
        rows = sorted([r for r in best.values() if r["dir"] == d], key=lambda r: (0 if r["id"] in notes else 1, r["priority"], r["id"]))
        out += ["## %s (%d)" % (title, len(rows)), "", "| Paper | Venue | Read | Remark |", "|---|---|---|---|"]
        for r in rows:
            if r["id"] in notes:
                read = "[%s](%s)" % ("draft note" if r["id"] in drafts else "note", notes[r["id"]]); n_note += 1
            else:
                read = "abstract"
            venue = r["venue"] if r["peer"] else "preprint"
            venue = re.sub(r"\s*\(.*", "", venue)[:40]
            link = "[%s](https://arxiv.org/abs/%s)" % (r["id"], r["id"]) if re.fullmatch(r"\d{4}\.\d{4,5}", r["id"]) else "link"
            rel = r["rel"]
            if len(rel) > 230:
                rel = rel[:230].rsplit(" ", 1)[0] + " ..."
            out.append("| %s %s | %s | %s | %s |" % (link, r["title"].replace("|", "/")[:90], venue, read, rel))
        out.append("")
    open(os.path.join(ROOT, "docs/READING_LIST.md"), "w").write("\n".join(out))
    print("wrote docs/READING_LIST.md:", len(best), "papers,", n_note, "with notes")


if __name__ == "__main__":
    main()
