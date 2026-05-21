from finance_tool import FinanceTools

class FinanceToolsTester:
    def __init__(self):
        self._tools = FinanceTools()

    def test_get_top_categories(self):
        result = self._tools.get_top_categories("2024-12-01", "2024-12-31", limit=5)
        print("Top categories (Dec 2024):")
        for item in result:
            print(f"  {item['category']}: ${item['total']}")

    def test_get_transactions_in_period(self):
        result = self._tools.get_transactions_in_period("2024-12-01", "2024-12-31", category="coffee")
        print(f"\nCoffee transactions (Dec 2024): {len(result)}")
        for item in result:
            print(f"  {item['date']}  {item['merchant']}  ${item['amount']}")

    def test_get_spending_by_category(self):
        result = self._tools.get_spending_by_category("2025-01-01", "2025-03-31", "delivery")
        print(f"\nDelivery spending (Q1 2025): total=${result['total']}, count={result['count']}, avg=${result['average']}")

    def test_get_spending_by_merchant(self):
        result = self._tools.get_spending_by_merchant("2025-01-01", "2025-03-31", limit=5)
        print("\nTop merchants (Q1 2025):")
        for item in result:
            print(f"  {item['merchant']}: ${item['total']}")

    def test_get_recent_transactions(self):
        result = self._tools.get_recent_transactions(limit=5)
        print("\nLast 5 transactions:")
        for item in result:
            print(f"  {item['date']}  {item['merchant']}  ${item['amount']}  [{item['account']}]")


if __name__ == "__main__":
    t = FinanceToolsTester()
    t.test_get_top_categories()
    t.test_get_transactions_in_period()
    t.test_get_spending_by_category()
    t.test_get_spending_by_merchant()
    t.test_get_recent_transactions()