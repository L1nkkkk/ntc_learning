"""Check planned payloads against deployed EXP-021B models, including non-power-of-two grids."""
import json
import unittest

from training.train001 import plan001


class PlanTests(unittest.TestCase):
    def test_historical_bytes(self):
        base = plan001.MATERIALS.parent / "data"
        for stage in ("b2", "b3"):
            archive = json.loads((base / stage / "raw.json").read_text(encoding="utf-8"))
            self.assertTrue(archive["models"])
            for row in archive["models"]:
                m = row["model"]
                with self.subTest(stage=stage, name=m["name"], arm=m["arm"]):
                    b = plan001.budget(m["side"], m["arch"], m["grid"])
                    for key in ("bc7", "fp16", "tail"):
                        self.assertEqual(b[key], m[key])
                    self.assertEqual(b["bc7"], sum(x["size"] for x in m["levels"]))

    def test_pairs_and_native_totals(self):
        rows = plan001.plan()
        names = [n for r in rows for n in r["materials"]]
        self.assertEqual(len(names), 6)
        self.assertEqual(len(set(names)), len(names))
        self.assertEqual([(r["source"], len(r["materials"])) for r in rows],
                         [(1024, 3), (2048, 1), (4096, 2)])
        for field, nbytes in (("b0_full", 68478172), ("g2_full", 54850016)):
            self.assertEqual(sum(len(r["materials"]) * r[field]["total"] for r in rows), nbytes)
        for row in rows:
            g, b = row["g2_full"], row["b0_matched"]
            self.assertEqual(g["grid"], row["b0_full"]["grid"])
            self.assertLess(b["grid"], g["grid"])
            self.assertEqual(b["tail"], g["tail"])
            self.assertEqual(row["g2_minus_matched_bytes"], g["total"] - b["total"])
            self.assertLess(abs(g["total"] / b["total"] - 1), 0.003)

    def test_block_rounding_and_invalid_layouts(self):
        self.assertEqual(plan001.chain_bytes(5), 16 * (4 + 1 + 1))
        for arch, grid in (("G2", 31), ("B0", 257), ("other", 256)):
            with self.assertRaises(ValueError):
                plan001.budget(256, arch, grid)


if __name__ == "__main__":
    unittest.main()
