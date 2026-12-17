import pytest

from retrieval import chunks, hybrid_retriever, source_name


def test_every_document_is_indexed():
    assert {source_name(c) for c in chunks} == {
        "checklist_hse_conduite.txt",
        "modele_rapport_incident.txt",
        "procedure_stockage_chimique.txt",
    }


def test_chunks_respect_the_size_limit():
    assert all(0 < len(c.page_content) <= 300 for c in chunks)


def test_accents_are_decoded_as_utf8():
    assert any("sécurité" in c.page_content for c in chunks)


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Que faire en cas de fuite de produit chimique ?", "procedure_stockage_chimique.txt"),
        ("Quel est le seuil de température critique ?", "checklist_hse_conduite.txt"),
        ("Comment structurer un rapport d'incident ?", "modele_rapport_incident.txt"),
    ],
)
def test_expected_source_is_in_the_top_results(question, expected):
    top = [source_name(d) for d in hybrid_retriever.invoke(question)[:3]]
    assert expected in top
