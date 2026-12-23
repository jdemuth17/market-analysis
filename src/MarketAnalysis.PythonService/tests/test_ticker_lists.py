"""Index lists come from Wikipedia tables; an empty list means the index silently isn't scanned."""

import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import ticker_lists


def test_nasdaq100_is_read_from_the_constituents_page(tmp_path):
    pages = {
        "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies":
            "<table><tr><th>Ticker</th><th>Company</th></tr>"
            "<tr><td>MSFT</td><td>Microsoft</td></tr><tr><td>AAPL</td><td>Apple</td></tr></table>",
    }
    with patch.object(ticker_lists, "CACHE_DIR", tmp_path), \
            patch.object(ticker_lists, "_fetch_html", side_effect=pages.__getitem__):
        assert ticker_lists.get_nasdaq100_tickers(use_cache=False) == ["AAPL", "MSFT"]
