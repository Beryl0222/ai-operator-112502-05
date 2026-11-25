import json
from pathlib import Path
import unittest


class FixtureContractTest(unittest.TestCase):
    def test_topk_fixture_exposes_tie_duplicate_and_withdrawal(self):
        base = Path(__file__).parents[1]
        payload = json.loads((base / "data/input.json").read_text(encoding="utf-8"))
        candidates = [candidate for shard in payload["shards"] for candidate in shard["candidates"]]
        self.assertEqual([candidate["doc_id"] for candidate in candidates].count("d1"), 2)
        self.assertEqual(sum(candidate["score"] == 0.7 for candidate in candidates), 2)
        self.assertIn("d2", payload["withdrawn"])

if __name__ == "__main__":
    unittest.main()
