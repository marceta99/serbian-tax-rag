"""Where each document comes from and since when it is valid. File name = data/raw/<doc_id>.pdf."""

_PURS = "https://www.purs.gov.rs/preduzetnici/pregled-propisa"

SOURCES = [
    {
        "doc_id": "pit",
        "title": "Zakon o porezu na dohodak građana",
        "short_name": "ZPDG",
        "kind": "law",
        "source_url": f"{_PURS}/zakoni/9941/zakon-o-porezu-na-dohodak-gradjana.html",
        "gazette": "Sl. glasnik RS 24/01 ... 109/25, 80/26",
        # Amendment 109/25 applies from 2026-01-01. The next one, 80/26, applies from 2027-01-01
        # and changes only the articles below.
        "valid_from": "2026-01-01",
        "valid_from_by_article": dict.fromkeys(["15a", "21v", "21g", "21d", "33a"], "2027-01-01"),
        "downloaded_at": "2026-12-12",
    },
    {
        "doc_id": "flat-rate-decree",
        "title": "Uredba o bližim uslovima, kriterijumima i elementima za paušalno oporezivanje "
        "obveznika poreza na prihode od samostalne delatnosti",
        "short_name": "Uredba o paušalnom oporezivanju",
        "kind": "decree",
        "source_url": f"{_PURS}/uredbe/6095/uredba-o-blizim-uslovima-kriterijumima-i-elementima-za-"
        "pausalno-oporezivanje-obveznika-poreza-na-prihode-od-samostalne-delatnosti.html",
        "gazette": "Sl. glasnik RS 94/19 ... 89/23, 115/25",
        "valid_from": "2025-12-27",
        "valid_from_by_article": {},
        "downloaded_at": "2026-12-12",
    },
    {
        "doc_id": "independence-test",
        "title": "Uputstvo za primenu člana 85 stav 1 tačka 17 Zakona o porezu na dohodak građana "
        "u poreskoj kontroli (test samostalnosti)",
        "short_name": "Uputstvo za test samostalnosti",
        "kind": "guide",
        "source_url": f"{_PURS}/uputstva/6177/uputstvo-za-primenu-testa-samostalnosti.html",
        "gazette": None,  # internal act no. 000-431-02-142/2020-1000, not published in the gazette
        "valid_from": "2020-02-26",
        "valid_from_by_article": {},
        "downloaded_at": "2026-12-12",
    },
]
