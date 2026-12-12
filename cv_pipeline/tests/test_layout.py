"""Ordre de lecture des documents à deux colonnes.

Les boîtes sont synthétiques : ce sont les géométries rencontrées dans
``cv_benchmark/real_cvs`` (bandeau à gauche ou à droite, rail de dates, en-tête
pleine largeur) réduites à l'essentiel.
"""
import unittest

from cv_pipeline.layout import Line, find_gutter, reading_order

WIDTH = 1000.0


def line(x0, y0, text, *, width=100.0, height=20.0):
    return Line(x0, y0, x0 + width, y0 + height, text)


def column(x0, texts, *, step=30.0, width=100.0, top=100.0):
    return [line(x0, top + i * step, t, width=width) for i, t in enumerate(texts)]


class GutterTests(unittest.TestCase):
    def test_single_column_has_no_gutter(self):
        lines = [line(100 + (i % 2) * 40, 100 + i * 30, "ligne de corps " * 4,
                      width=800) for i in range(12)]
        self.assertIsNone(find_gutter(lines, WIDTH))
        self.assertEqual(reading_order(lines, WIDTH), list(range(len(lines))))

    def test_left_sidebar_is_found(self):
        """Deux colonnes autonomes : leurs lignes de base ne coïncident pas."""
        lines = column(50, ["contact"] * 6, width=250) + \
            column(400, ["corps de cv " * 5] * 6, width=550, top=105, step=41)
        self.assertIsNotNone(find_gutter(lines, WIDTH))

    def test_date_rail_is_not_a_gutter(self):
        """Un rail de dates est étroit : le couper détacherait les dates."""
        lines = [line(100, 100 + i * 30, "Expérience professionnelle " * 3, width=600)
                 for i in range(10)]
        lines += [line(760, 100 + i * 90, "2019-2021", width=120) for i in range(4)]
        self.assertIsNone(find_gutter(lines, WIDTH))

    def test_narrow_sidebar_is_not_split(self):
        """Bandeau trop étroit : on préfère l'ordre d'origine à un mauvais choix."""
        lines = column(20, ["python"] * 10, width=100) + \
            column(300, ["corps de cv " * 6] * 10, width=650)
        self.assertIsNone(find_gutter(lines, WIDTH))

    def test_sidebar_text_narrower_than_its_band(self):
        """Bandeau réel : le texte s'arrête avant le bord, la bande reste large.

        Géométrie de ``cv_benchmark/data/pdfs/*__sidebar__native.pdf`` (page de
        595 pt) : texte du bandeau sur 16 % de la page, gouttière à 28 %.
        """
        width = 595.0
        side = [line(22.7, 66 + i * 30, "COMPÉTENCES", width=97) for i in range(8)]
        main = [line(218.8, 53 + i * 30, "corps de cv " * 4, width=330)
                for i in range(8)]
        cut = find_gutter(side + main, width)
        self.assertIsNotNone(cut)
        texts = [ln.text for ln in side + main]
        ordered = [texts[i] for i in reading_order(side + main, width)]
        self.assertEqual(ordered[-1], "COMPÉTENCES")

    def test_table_cells_sharing_baselines_are_not_split(self):
        """CV en tableau sans prose transversale : les cellules se répondent.

        Chaque libellé commence exactement à la hauteur de sa valeur : c'est une
        ligne de tableau, pas deux colonnes. Le couper détacherait les libellés.
        """
        lines = [line(50, 20 + i * 40, "libellé", width=120) for i in range(10)]
        lines += [line(240, 20 + i * 40, "valeur", width=140) for i in range(10)]
        self.assertIsNone(find_gutter(lines, WIDTH))

    def test_table_rows_are_not_split(self):
        """CV en tableau : libellés à gauche, contenu à droite, prose qui traverse.

        La gouttière apparente ne court que sur les lignes du tableau ; les
        lignes de prose qui l'enjambent montrent que le flux passe d'une
        colonne à l'autre et ne doit pas être réordonné.
        """
        lines = [line(50, 20 + i * 40, "libellé", width=120) for i in range(8)]
        lines += [line(200, 20 + i * 40, "valeur", width=140) for i in range(8)]
        lines += [line(45, 340 + i * 20, "prose qui court sur toute la largeur " * 2,
                       width=500) for i in range(5)]
        self.assertIsNone(find_gutter(lines, WIDTH))


class OrderTests(unittest.TestCase):
    def setUp(self):
        self.side = column(50, ["COMPÉTENCES", "python", "java", "sql", "git", "docker"],
                           width=250)
        self.main = column(400, ["Expérience 1", "Stage chez ACME", "2019-2021",
                                 "Expérience 2", "CDI chez BETA", "2015-2019"],
                           width=550, top=112, step=41)
        self.lines = self.side + self.main

    def test_main_column_comes_first(self):
        order = reading_order(self.lines, WIDTH)
        texts = [self.lines[i].text for i in order]
        self.assertEqual(texts[:6], [ln.text for ln in self.main])
        self.assertEqual(texts[6:], [ln.text for ln in self.side])

    def test_interleaved_input_is_reordered(self):
        shuffled = [self.lines[i] for i in (0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11)]
        texts = [shuffled[i].text for i in reading_order(shuffled, WIDTH)]
        self.assertEqual(texts.count("Expérience 1"), 1)
        self.assertLess(texts.index("Expérience 2"), texts.index("COMPÉTENCES"))

    def test_spanning_header_stays_at_its_height(self):
        header = line(50, 40, "KENZA BOULAHYA", width=900)
        lines = [header] + self.side + self.main
        texts = [lines[i].text for i in reading_order(lines, WIDTH)]
        self.assertEqual(texts[0], "KENZA BOULAHYA")
        self.assertLess(texts.index("KENZA BOULAHYA"), texts.index("Expérience 1"))

    def test_right_sidebar(self):
        side = [ln for ln in column(760, ["LANGUES", "arabe", "français", "anglais"],
                                    width=200)]
        main = column(60, ["Profil " * 8] * 4, width=650, top=103, step=39)
        texts = [ln.text for ln in main + side]
        lines = main + side
        ordered = [lines[i].text for i in reading_order(lines, WIDTH)]
        self.assertEqual(ordered[:4], texts[:4])
        self.assertEqual(ordered[4:], texts[4:])


if __name__ == "__main__":
    unittest.main()
