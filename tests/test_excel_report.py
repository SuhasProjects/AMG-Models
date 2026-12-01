"""Run with unittest discovery; install xlsx-evaluate to include formula checks."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from openpyxl import load_workbook

from reports.excel_report import create_excel_report, _leg_pnl

try:
    from xlsx_evaluate import Evaluator, ModelCompiler
except ImportError:
    Evaluator = ModelCompiler = None


TEMPLATE = Path(__file__).resolve().parents[1] / "templates" / "AMG_Excel.xlsx"


def leg(option_type="call", position="long", strike=100, premium=2, quantity=100):
    return {
        "asset_class": "equity", "S": 100, "K": strike, "T": 1,
        "sigma": .2, "r": .04, "q": 0, "option_type": option_type,
        "position": position, "quantity": quantity, "actual_price": premium,
        "price": 3, "mc_price": 4,
    }


def evaluator(workbook):
    # All formulas live on Output; explicit Input references stay cross-sheet.
    # The dictionary compiler needs absolute-reference markers removed. This
    # affects only evaluation in tests, not formulas saved in the workbook.
    cells = {
        f"{sheet.title}!{cell.coordinate}": (
            cell.value.replace("$", "") if cell.data_type == "f" else cell.value
        )
        for sheet in workbook for row in sheet for cell in row
        if cell.value is not None
    }
    return Evaluator(ModelCompiler().read_and_parse_dict(cells, default_sheet="Output"))


class ExcelReportTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def report(self, legs, template=TEMPLATE):
        path = Path(self.directory.name) / "report.xlsx"
        create_excel_report({"legs": legs, "totals": {}}, 100, template, path)
        workbook = load_workbook(path)
        self.addCleanup(workbook.close)
        return workbook

    def test_export_preserves_chart_and_enables_recalculation(self):
        workbook = self.report([leg()])
        output = workbook["Output"]
        self.assertEqual(len(output._charts), 1)
        chart = output._charts[0]
        self.assertEqual(chart.series[0].cat.numRef.f, "Output!$O$2:$O$51")
        self.assertEqual(chart.series[0].val.numRef.f, "Output!$T$2:$T$51")
        self.assertIsNone(chart.y_axis.scaling.min)
        self.assertIsNone(chart.y_axis.scaling.max)
        self.assertEqual(workbook.calculation.calcMode, "auto")
        self.assertTrue(workbook.calculation.fullCalcOnLoad)
        self.assertEqual(workbook["Input"]["B24"].value, 2)

    @unittest.skipIf(Evaluator is None, "Install xlsx-evaluate to evaluate Excel formulas")
    def test_mixed_legs_match_python_payoffs_at_every_price(self):
        legs = [leg(quantity=80000, premium=.6),
                leg(position="short", strike=110),
                leg(option_type="put", strike=95),
                leg(option_type="put", position="short", strike=90, premium=0)]
        workbook = self.report(legs)
        calc = evaluator(workbook)
        self.assertEqual(workbook["Input"]["K24"].value, 3)  # Premium fallback
        for row in range(2, 52):
            spot = float(calc.evaluate(f"Output!O{row}"))
            expected = [_leg_pnl(spot, item) for item in legs]
            for col, value in zip("PQRS", expected):
                self.assertAlmostEqual(float(calc.evaluate(f"Output!{col}{row}")), value)
            self.assertAlmostEqual(float(calc.evaluate(f"Output!T{row}")), sum(expected))

    @unittest.skipIf(Evaluator is None, "Install xlsx-evaluate to evaluate Excel formulas")
    def test_scale_and_leg_edits_recalculate_payoffs(self):
        workbook = self.report([leg()])
        calc = evaluator(workbook)
        for cell, value in [("Output!K7", 90), ("Output!K8", 1)]:
            calc.set_cell_value(cell, value)
        self.assertEqual(float(calc.evaluate("Output!T2")), -200)
        self.assertEqual(float(calc.evaluate("Output!T51")), 3700)
        calc.set_cell_value("Output!K7", 120)
        calc.set_cell_value("Output!K8", .25)
        # A fresh evaluator discards its dependency cache after input edits.
        calc = Evaluator(calc.model)
        self.assertEqual(float(calc.evaluate("Output!O51")), 132.25)
        self.assertEqual(float(calc.evaluate("Output!T51")), 3025)
        for cell, value, expected in [
            ("Input!B14", 125, 525),
            ("Input!B23", 200, 1050),
            ("Input!B24", 0, 1450),
            ("Input!B16", "Short", -1450),
            ("Input!B15", "Put", 0),
            ("Input!B14", 140, -1550),
        ]:
            calc.set_cell_value(cell, value)
            calc = Evaluator(calc.model)
            self.assertEqual(float(calc.evaluate("Output!T51")), expected)
        for col in "QRS":
            self.assertEqual(float(calc.evaluate(f"Output!{col}51")), 0)

    @unittest.skipIf(Evaluator is None, "Install xlsx-evaluate to evaluate Excel formulas")
    def test_reusing_report_clears_removed_legs(self):
        previous = self.report([leg(), leg(option_type="put")])
        previous_path = Path(self.directory.name) / "previous.xlsx"
        previous.save(previous_path)
        workbook = self.report([leg()], template=previous_path)
        self.assertIsNone(workbook["Input"]["E24"].value)
        calc = evaluator(workbook)
        self.assertEqual(float(calc.evaluate("Output!Q51")), 0)
        self.assertEqual(str(calc.evaluate("Output!Q1")), "")


if __name__ == "__main__":
    unittest.main()
