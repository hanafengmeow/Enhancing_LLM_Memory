"""Fixed few-shot example tuples, BibTeX name inversion, and zero-overlap checks.

Verbatim paper examples come from Minyan's formats.py (FEWSHOT and FEWSHOT_ALT).
PopQA uses three fixed outside examples shared across all Track B cells regardless
of relation (no relation-conditioned example dropping).
"""

from __future__ import annotations

FEWSHOT = (
    {
        "paper_id": "66d890912381e2536d2dbc117a0ce59158c3be90",
        "title": "Limits on super-resolution and how to break them",
        "year": 2000,
        "authors": ["Simon Baker", "Takeo Kanade"],
    },
    {
        "paper_id": "7618c6ae2c05cd2b6ea24f6c2e4bfd26079bd5d6",
        "title": "Biomass-derived carbon: synthesis and applications in energy storage and conversion",
        "year": 2016,
        "authors": ["Jiang Deng", "Mingming Li", "Yong Wang"],
    },
    {
        "paper_id": "3d1f9a530e710fdd4e2313bda4c8a1f574e60ab6",
        "title": "Neural Factorization Machines for Sparse Predictive Analytics",
        "year": 2017,
        "authors": ["Xiangnan He", "Tat-Seng Chua"],
    },
)

FEWSHOT_ALT = {
    "bib3x1": (
        {
            "paper_id": "a2bdde6772b13a5c41ae5952246591634663459c",
            "title": "Micro and nano-fabrication of biodegradable polymers for drug delivery.",
            "year": 2004,
            "authors": ["Yi Lu", "Shaochen Chen"],
        },
        {
            "paper_id": "259675a6630080b19729ce1b553ce43bf1a741b3",
            "title": "Catalytic pyrolysis of polyethylene",
            "year": 2002,
            "authors": ["Ranbir Bagri", "Paul T. Williams"],
        },
        {
            "paper_id": "4177ec52d1b80ed57f2e72b0f9a42365f1a8598d",
            "title": "Speech recognition with deep recurrent neural networks",
            "year": 2013,
            "authors": ["Alex Graves", "Abdel-rahman Mohamed", "Geoffrey E. Hinton"],
        },
    ),
    "bib3x2": (
        {
            "paper_id": "e9cb3cf674fc1b84d1fb0b41bd3838becdc06265",
            "title": "Cerium oxide nanoparticle: a remarkably versatile rare earth nanomaterial for biological applications",
            "year": 2014,
            "authors": ["Can Xu", "Xiaogang Qu"],
        },
        {
            "paper_id": "a93a20b08a512bd199e16c8dae80f6251e4e6acb",
            "title": "Controlling Cholesterol Synthesis beyond 3-Hydroxy-3-methylglutaryl-CoA Reductase (HMGCR)*",
            "year": 2013,
            "authors": ["Laura J. Sharpe", "Andrew J. Brown"],
        },
        {
            "paper_id": "be6384521d3490bdcf904cee408b71acf8c7d6b9",
            "title": "Haar wavelet operational matrix of fractional order integration and its applications in solving the fractional order differential equations",
            "year": 2010,
            "authors": ["Yuanlu Li", "Weiwei Zhao"],
        },
    ),
    "bib3x3": (
        {
            "paper_id": "a53bc4ad669436ae4e3e25491f6409099ce96d0f",
            "title": "Nrf2-Keap1 regulation of cellular defense mechanisms against electrophiles and reactive oxygen species.",
            "year": 2006,
            "authors": ["Makoto Kobayashi", "Masayuki Yamamoto"],
        },
        {
            "paper_id": "99d40be5b242875c8330d57a8356275b692a3728",
            "title": "Sequential crystallization of sea urchin-like bimetallic (Ni, Co) carbonate hydroxide and its morphology conserved conversion to porous NiCo2O4 spinel for pseudocapacitors",
            "year": 2011,
            "authors": ["Junwu Xiao", "Shihe Yang"],
        },
        {
            "paper_id": "5c05e4f31a4b6f8d4f798fbaaacb2653ad2d3f3f",
            "title": "Adaptive web search based on user profile constructed without any effort from users",
            "year": 2004,
            "authors": ["Kazunari Sugiyama", "Kenji Hatano", "Masatoshi Yoshikawa"],
        },
    ),
}

FEWSHOT_IDS: frozenset[str] = frozenset(e["paper_id"] for e in FEWSHOT)

POPQA_FEWSHOT = (
    {"qid": "outside:1", "question": "Who is the author of Moby-Dick?", "answer": "Herman Melville"},
    {"qid": "outside:12", "question": "In what city was Albert Einstein born?", "answer": "Ulm"},
    {"qid": "outside:4", "question": "What color is chlorophyll?", "answer": "green"},
)


def bibtex_name(name: str) -> str:
    """"Tat-Seng Chua" -> "Chua, Tat-Seng" (the example authors have one-word surnames)."""
    first, _, last = name.rpartition(" ")
    return f"{last}, {first}" if first else last


def paper_examples_for(paper_id: str) -> tuple[tuple[dict, ...], str]:
    """Return the 3-shot example tuple and shot_set label for a paper without self-leakage."""
    if paper_id in FEWSHOT_IDS:
        return FEWSHOT_ALT["bib3x1"], "fewshot_alt_bib3x1"
    return FEWSHOT, "fewshot_main"


def assert_zero_overlap(papers: list[dict], popqa_rows: list[dict]) -> None:
    """Refuse any overlap between few-shot examples and evaluation sets."""
    main_ids = {e["paper_id"] for e in FEWSHOT}
    alt1_ids = {e["paper_id"] for e in FEWSHOT_ALT["bib3x1"]}
    overlap = main_ids & alt1_ids
    if overlap:
        raise ValueError(f"FEWSHOT and FEWSHOT_ALT['bib3x1'] share paper_id(s): {sorted(overlap)}")

    all_example_ids: list[str] = list(main_ids)
    for name, group in FEWSHOT_ALT.items():
        gids = [e["paper_id"] for e in group]
        if set(gids) & set(all_example_ids):
            dup = sorted(set(gids) & set(all_example_ids))
            raise ValueError(f"example set {name!r} overlaps earlier example paper_id(s): {dup}")
        all_example_ids.extend(gids)

    by_id = {p["paper_id"]: p for p in papers}
    for pid in sorted(all_example_ids):
        if pid not in by_id:
            raise ValueError(f"example paper_id {pid!r} not found in papers")
        msplit = by_id[pid].get("minyan_split")
        if msplit != "tune":
            raise ValueError(f"example paper_id {pid!r} has minyan_split={msplit!r}, expected 'tune'")

    q_set = {r["question"].strip().lower() for r in popqa_rows}
    gold_set = {
        ans.strip().lower()
        for r in popqa_rows
        for ans in r["possible_answers"]
    }
    for ex in POPQA_FEWSHOT:
        if ex["question"].strip().lower() in q_set:
            raise ValueError(f"POPQA_FEWSHOT question collides with popqa_test.tsv: {ex['question']!r}")
        if ex["answer"].strip().lower() in gold_set:
            raise ValueError(f"POPQA_FEWSHOT answer collides with popqa_test.tsv gold: {ex['answer']!r}")
