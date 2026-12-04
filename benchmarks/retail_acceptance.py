import pandas as pd

RETAIL_QUESTIONS = [
    "Calculate net recorded revenue as Quantity times UnitPrice across all rows, including negative quantities.",
    "Calculate net recorded revenue using the same formula for United Kingdom only.",
    "Now restrict that calculation to December 2010, using day-month-year InvoiceDate and retaining the United Kingdom filter.",
    "Now exclude cancelled invoices (InvoiceNo beginning with C), retaining both filters.",
    "Across the entire dataset, count records with missing CustomerID, ignoring previous filters.",
    "Across the entire dataset, calculate net recorded revenue by Country and identify the highest country.",
    "What is the total net revenue across the entire dataset?",
    "Which five products generated the highest revenue?",
    "Create a bar chart of the top 10 countries by revenue, excluding the United Kingdom.",
]


def retail_expected(path, question):
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="cp1252")
    revenue = df.Quantity * df.UnitPrice
    uk = df.Country.eq("United Kingdom")
    dates = pd.to_datetime(df.InvoiceDate, format="%d-%m-%Y %H:%M", errors="raise")
    december = dates.dt.year.eq(2010) & dates.dt.month.eq(12)
    active = ~df.InvoiceNo.astype(str).str.upper().str.startswith("C")
    index = RETAIL_QUESTIONS.index(question)
    if index == 6:
        return [f"{revenue.sum():,.2f}"]
    if index == 7:
        totals = revenue.groupby(df.StockCode).sum().nlargest(5)
        return [(str(label), f"{value:,.2f}") for label, value in totals.items()]
    if index == 8:
        totals = revenue[~uk].groupby(df.Country[~uk]).sum().nlargest(10)
        return [(str(label), f"{value:,.2f}") for label, value in totals.items()]
    if index == 4:
        return [f"{df.CustomerID.isna().sum():,}"]
    if index == 5:
        totals = revenue.groupby(df.Country).sum()
        return [(str(label), f"{value:,.2f}") for label, value in totals.items()]
    masks = [pd.Series(True, index=df.index), uk, uk & december, uk & december & active]
    return [f"{revenue[masks[index]].sum():,.2f}"]
