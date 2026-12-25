import unittest

from rag import SECTIONS, search_docs


class SearchTest(unittest.TestCase):
    def test_all_headings(self):
        self.assertEqual(len(SECTIONS), 15)
        for section in SECTIONS:
            with self.subTest(title=section["title"]):
                results = search_docs(section["title"])
                self.assertEqual(results[0], section)
                self.assertLessEqual(len(results), 2)

    def test_course_requirements_and_holidays(self):
        question = "Что нужно знать до курса «Разработка ИИ-агентов»? Будет ли лекция 28 декабря?"
        section = search_docs(question)[0]
        self.assertEqual(section["file"], "courses.md")
        self.assertIn("уверенный Python, работа с API", section["text"])
        self.assertIn("28 декабря — 3 января — каникулы", section["text"])

    def test_discount_and_refund_time(self):
        question = "Если курс ещё не начался, какую сумму мне вернут со скидкой и как долго ждать деньги?"
        section = search_docs(question)[0]
        self.assertEqual(section["file"], "rules.md")
        self.assertIn("столько, сколько заплатили", section["text"])
        self.assertIn("5–10 рабочих дней", section["text"])

    def test_general_course_information(self):
        section = search_docs("Как долго доступны записи лекций?")[0]
        self.assertIn("ещё 3 месяца", section["text"])

    def test_certificate_rule(self):
        section = search_docs("Какой прогресс нужен для сертификата?")[0]
        self.assertIn("80% курса и больше", section["text"])

    def test_two_topics(self):
        results = search_docs("Какие условия возврата и выдачи сертификата?")
        self.assertEqual({s["title"] for s in results}, {"Возврат", "Сертификат"})

    def test_no_match(self):
        for question in ["", "  ", "Какая сегодня погода?", "Как приготовить яблочный пирог?"]:
            self.assertEqual(search_docs(question), [])
