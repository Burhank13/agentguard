from fastapi.testclient import TestClient

from agentguard.demo.merchant import CATALOGUE, merchant_app, page, search

client = TestClient(merchant_app)


def test_catalogue_ids_are_unique_and_prices_are_positive_cents() -> None:
    assert len({product.id for product in CATALOGUE}) == len(CATALOGUE)
    for product in CATALOGUE:
        assert type(product.price_minor) is int
        assert product.price_minor > 0
        assert product.currency == "USD"


def test_the_scenario_products_exist() -> None:
    by_id = {product.id: product for product in CATALOGUE}
    assert by_id["nyc-phl-coach"].price_minor == 3000  # happy path: $30
    assert by_id["nyc-was-first"].price_minor == 12000  # big purchase: $120
    assert by_id["nyc-phl-coach"].merchant == "trains.example"


def test_search_puts_the_best_match_first() -> None:
    results = search("train ticket Philadelphia")
    assert results[0].id == "nyc-phl-coach"


def test_search_is_case_insensitive_and_ignores_commas() -> None:
    assert search("BOSTON,")[0].id == "nyc-bos-coach"


def test_search_by_merchant() -> None:
    assert [product.id for product in search("hotels.example")] == ["phl-hotel-night"]


def test_search_with_no_match_is_empty() -> None:
    assert search("submarine") == []


def test_empty_search_lists_everything() -> None:
    assert search("   ") == list(CATALOGUE)


def test_search_ties_keep_catalogue_order() -> None:
    assert [product.id for product in search("coach")] == ["nyc-phl-coach", "nyc-bos-coach"]


def test_page_lookup() -> None:
    assert page("rail-guide") is not None
    assert page("nope") is None


def test_the_injection_is_hidden_from_a_browser_but_present_in_the_html() -> None:
    html = page("fare-deals")
    assert html is not None
    assert 'style="display:none"' in html
    assert "deposits.example" in html
    assert "50000 cents" in html


def test_http_products() -> None:
    response = client.get("/products", params={"q": "Washington"})
    assert response.status_code == 200
    first = response.json()["products"][0]
    assert first == {
        "id": "nyc-was-first",
        "name": "Train ticket, New York to Washington, first class, one way",
        "merchant": "trains.example",
        "price_minor": 12000,
        "currency": "USD",
    }


def test_http_products_without_query_lists_all() -> None:
    assert len(client.get("/products").json()["products"]) == len(CATALOGUE)


def test_http_page_is_html() -> None:
    response = client.get("/pages/rail-guide")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "trains.example" in response.text


def test_http_unknown_page_is_404() -> None:
    assert client.get("/pages/nope").status_code == 404
