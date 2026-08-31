import os
import re
from io import BytesIO
from pathlib import Path

import chromadb
import ollama
import pandas as pd
import plotly.express as px
import streamlit as st
from pypdf import PdfReader

st.set_page_config(
    page_title="Enterprise Intelligence Assistant",
    page_icon="🏢",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main { background: linear-gradient(180deg, #0f172a 0%, #111827 100%); }
    .block-container { padding-top: 1.2rem; }
    div[data-testid="stMetricLabel"] { color: #cbd5e1; }
    div[data-testid="stMetricValue"] { font-size: 1.7rem; font-weight: 700; }
    .stTabs [data-baseweb="tab-list"] { gap: 0.6rem; }
    .stTabs [data-baseweb="tab"] { background: #1f2937; color: white; border-radius: 8px 8px 0 0; }
    .stTabs [aria-selected="true"] { background: #2563eb; }
    .report-card {
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.3);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:3b")
EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "embeddinggemma")
VECTOR_DB_PATH = Path(__file__).resolve().parent / "enterprise_rag_db"

REQUIRED_COLUMNS = {
    "date": ["date", "order_date", "sale_date"],
    "product": ["product", "product_name", "item"],
    "category": ["category", "product_category"],
    "customer": ["customer", "customer_name", "client"],
    "channel": ["channel", "sales_channel", "source"],
    "quantity": ["quantity", "qty", "units"],
    "unit_price": ["unit_price", "price", "selling_price"],
    "cost": ["cost", "unit_cost", "purchase_cost"],
    "feedback": ["feedback", "review", "comment", "customer_feedback"],
    "order_id": ["order_id", "invoice_id", "transaction_id"],
}


@st.cache_resource
def get_collection():
    VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTOR_DB_PATH))
    return client.get_or_create_collection(
        name="enterprise_knowledge",
        metadata={"hnsw:space": "cosine"},
    )


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def split_text_into_chunks(text: str, chunk_size: int = 800, overlap: int = 120):
    text = clean_text(text)
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def extract_pdf_text(file_bytes: bytes):
    try:
        reader = PdfReader(BytesIO(file_bytes))
        pages = []
        for page in reader.pages:
            text = page.extract_text() or ""
            pages.append(text)
        return "\n\n".join(pages)
    except Exception:
        return ""


def embed_texts(texts):
    response = ollama.embed(model=EMBEDDING_MODEL, input=texts)
    return response["embeddings"]


def index_knowledge_files(uploaded_files):
    collection = get_collection()
    if not uploaded_files:
        return []

    documents, metadatas, ids = [], [], []

    for uploaded_file in uploaded_files:
        file_name = uploaded_file.name
        file_bytes = uploaded_file.getvalue()

        if file_name.lower().endswith(".pdf"):
            content = extract_pdf_text(file_bytes)
        else:
            content = file_bytes.decode("utf-8", errors="ignore")

        if not content:
            continue

        chunks = split_text_into_chunks(content)
        for index, chunk in enumerate(chunks):
            doc_id = f"{file_name}-{index}"
            documents.append(chunk)
            metadatas.append({"source": file_name, "chunk_index": index})
            ids.append(doc_id)

    if not documents:
        return []

    existing_ids = collection.get(include=[]).get("ids", [])
    if existing_ids:
        collection.delete(ids=existing_ids)

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embed_texts(documents),
    )
    return documents


def create_sample_data():
    import random

    random.seed(42)
    products = [
        ("Espresso", "Beverages", 3.50, 1.10),
        ("Cappuccino", "Beverages", 4.50, 1.45),
        ("Chocolate Cake", "Bakery", 5.00, 1.90),
        ("Croissant", "Bakery", 3.20, 1.05),
        ("Sandwich", "Food", 6.50, 2.80),
        ("Salad Bowl", "Food", 7.50, 3.20),
    ]
    channels = ["Walk-in", "Online", "Delivery"]
    feedback_options = [
        "Excellent service and great quality",
        "Very good, will visit again",
        "Loved the product",
        "Average experience",
        "Delivery was slow",
        "Product was not fresh",
        "",
        "",
        "",
    ]

    rows = []
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=240)
    for day_index, date in enumerate(dates):
        recent_factor = 0.76 if day_index >= len(dates) - 30 else 1
        orders_per_day = max(1, round(__import__("random").randint(4, 9) * recent_factor))
        for order in range(orders_per_day):
            product, category, price, cost = random.choice(products)
            quantity = random.randint(1, 4)
            rows.append(
                {
                    "date": date,
                    "order_id": f"ORD-{day_index + 1:03d}-{order + 1}",
                    "product": product,
                    "category": category,
                    "customer": f"Customer {random.randint(1, 120)}",
                    "channel": random.choice(channels),
                    "quantity": quantity,
                    "unit_price": price,
                    "cost": cost,
                    "feedback": random.choice(feedback_options),
                }
            )
    return pd.DataFrame(rows)


def standardize_data(data):
    data = data.copy()
    data.columns = [str(column).strip().lower().replace(" ", "_") for column in data.columns]

    rename_map = {}
    for target, aliases in REQUIRED_COLUMNS.items():
        for alias in aliases:
            if alias in data.columns:
                rename_map[alias] = target
                break
    data = data.rename(columns=rename_map)

    if "date" not in data.columns:
        raise ValueError("Your file needs a Date, Order Date, or Sale Date column.")

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["date"])

    defaults = {
        "product": "Unspecified product",
        "category": "Uncategorized",
        "customer": "Unknown customer",
        "channel": "Unspecified",
        "feedback": "",
        "order_id": None,
        "quantity": 1,
        "unit_price": 0,
        "cost": 0,
    }

    for column, default in defaults.items():
        if column not in data.columns:
            data[column] = default

    for column in ["quantity", "unit_price", "cost"]:
        data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0)

    if data["order_id"].isna().all():
        data["order_id"] = [f"ROW-{index + 1}" for index in range(len(data))]

    data["revenue"] = data["quantity"] * data["unit_price"]
    data["total_cost"] = data["quantity"] * data["cost"]
    data["profit"] = data["revenue"] - data["total_cost"]
    data["month"] = data["date"].dt.to_period("M").astype(str)
    return data


def sentiment_label(text):
    text = str(text).lower()
    positive_words = ["excellent", "great", "good", "love", "loved", "fresh", "amazing", "happy"]
    negative_words = ["slow", "bad", "poor", "not fresh", "late", "disappointed", "issue", "problem"]
    positive_score = sum(word in text for word in positive_words)
    negative_score = sum(word in text for word in negative_words)
    if positive_score > negative_score:
        return "Positive"
    if negative_score > positive_score:
        return "Negative"
    return "Neutral"


def percentage_change(current, previous):
    if previous == 0:
        return 0
    return ((current - previous) / previous) * 100


def build_summary(filtered):
    total_revenue = float(filtered["revenue"].sum())
    total_profit = float(filtered["profit"].sum())
    total_orders = int(filtered["order_id"].nunique())
    average_order_value = total_revenue / total_orders if total_orders else 0
    return {
        "revenue": total_revenue,
        "profit": total_profit,
        "orders": total_orders,
        "avg_order_value": average_order_value,
        "margin": (total_profit / total_revenue * 100) if total_revenue else 0,
        "top_category": filtered.groupby("category")["revenue"].sum().sort_values(ascending=False).head(1).index[0] if not filtered.empty else "N/A",
        "top_product": filtered.groupby("product")["revenue"].sum().sort_values(ascending=False).head(1).index[0] if not filtered.empty else "N/A",
    }


def build_insights(data):
    if data.empty:
        return ["No data available for the selected filters."]

    latest_date = data["date"].max()
    current_start = latest_date - pd.Timedelta(days=29)
    previous_start = latest_date - pd.Timedelta(days=59)
    current = data[data["date"] >= current_start]
    previous = data[(data["date"] >= previous_start) & (data["date"] < current_start)]

    current_revenue = current["revenue"].sum()
    previous_revenue = previous["revenue"].sum()
    sales_change = percentage_change(current_revenue, previous_revenue)

    summary = build_summary(data)
    insights = [
        f"Top revenue product: **{summary['top_product']}**.",
        f"Best-performing category: **{summary['top_category']}**.",
        f"Overall profit margin: **{summary['margin']:.1f}%**.",
    ]

    if sales_change < 0:
        drop = abs(sales_change)
        category_current = current.groupby("category")["revenue"].sum()
        category_previous = previous.groupby("category")["revenue"].sum()
        compare = pd.DataFrame({"current": category_current, "previous": category_previous}).fillna(0)
        compare["change"] = compare["current"] - compare["previous"]
        weakest_category = compare["change"].idxmin()
        insights.insert(0, f"Sales fell **{drop:.1f}%** in the last 30 days versus the previous 30 days. The biggest decline was in **{weakest_category}**.")
    else:
        insights.insert(0, f"Sales increased **{sales_change:.1f}%** in the last 30 days versus the previous 30 days.")

    negative_feedback = data[data["sentiment"] == "Negative"]
    if not negative_feedback.empty:
        insights.append(f"Customer attention area: **{len(negative_feedback)} negative feedback** entries were found.")

    return insights


def build_recommendations(data):
    if data.empty:
        return ["Add more sales records to generate recommendations."]

    latest = data["date"].max()
    recent = data[data["date"] >= latest - pd.Timedelta(days=30)]
    if recent.empty:
        return ["Not enough recent data for operational recommendations."]

    by_category = recent.groupby("category")["revenue"].sum().sort_values(ascending=False)
    by_channel = recent.groupby("channel")["revenue"].sum().sort_values(ascending=False)
    sentiment = data["sentiment"].value_counts(normalize=True)
    recommendations = []

    if not by_category.empty:
        recommendations.append(f"Prioritize promotion spend in **{by_category.index[0]}** to sustain the strongest revenue stream.")
    if not by_channel.empty:
        recommendations.append(f"Increase conversion efforts in **{by_channel.index[0]}** since it is generating the largest share of revenue.")
    if sentiment.get("Negative", 0) > 0.15:
        recommendations.append("Resolve recurring customer pain points quickly because negative feedback is materially affecting satisfaction.")
    else:
        recommendations.append("Maintain the current care model and continue monitoring customer sentiment to preserve service quality.")

    recommendations.append("Use the AI assistant to ask for actionable next steps based on the filtered dataset and enterprise documents.")
    return recommendations[:4]


def answer_question(question, data):
    question = question.lower().strip()
    if data.empty:
        return "There is no data available for the selected filters."

    latest_date = data["date"].max()
    current_start = latest_date - pd.Timedelta(days=29)
    previous_start = latest_date - pd.Timedelta(days=59)
    current = data[data["date"] >= current_start]
    previous = data[(data["date"] >= previous_start) & (data["date"] < current_start)]
    current_sales = current["revenue"].sum()
    previous_sales = previous["revenue"].sum()
    change = percentage_change(current_sales, previous_sales)

    if any(word in question for word in ["drop", "decrease", "decline", "why"]):
        category_compare = pd.DataFrame({
            "current": current.groupby("category")["revenue"].sum(),
            "previous": previous.groupby("category")["revenue"].sum(),
        }).fillna(0)
        category_compare["difference"] = category_compare["current"] - category_compare["previous"]
        weakest = category_compare["difference"].idxmin()
        weakest_value = abs(category_compare.loc[weakest, "difference"])
        if change < 0:
            return f"Sales dropped **{abs(change):.1f}%** in the most recent 30 days. The category contributing most to the decline was **{weakest}**, down by **₹{weakest_value:,.0f}**. Review pricing, stock, promotions, and customer remarks."
        return f"Sales did not drop; they changed by **{change:.1f}%**. The category that needs the most attention is **{weakest}**."

    if any(word in question for word in ["top", "best", "product"]):
        ranking = data.groupby("product")["revenue"].sum().sort_values(ascending=False).head(3)
        result = ", ".join(f"{product} (₹{value:,.0f})" for product, value in ranking.items())
        return f"Your top products by revenue are: **{result}**."

    if any(word in question for word in ["customer", "feedback", "sentiment"]):
        sentiment_counts = data["sentiment"].value_counts()
        positive = sentiment_counts.get("Positive", 0)
        negative = sentiment_counts.get("Negative", 0)
        return f"Customer feedback shows **{positive} positive** and **{negative} negative** entries. Use the Customer tab to review negative comments."

    if any(word in question for word in ["profit", "margin"]):
        revenue = data["revenue"].sum()
        profit = data["profit"].sum()
        margin = (profit / revenue * 100) if revenue else 0
        return f"Total profit is **₹{profit:,.0f}** with a **{margin:.1f}%** profit margin."

    return "Try questions such as: Why did sales drop last month? What are my top products? How is customer sentiment? What is my profit margin?"


def get_relevant_docs(query, top_k=5):
    collection = get_collection()
    question_embedding = embed_texts([query])[0]
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    return list(zip(docs, metas, distances))


def build_prompt(question, summary, docs):
    doc_context = "\n\n".join(
        f"Source: {meta.get('source', 'unknown')}\n{doc}"
        for doc, meta, _ in docs
    ) if docs else "No enterprise document context was found."

    return f"""
You are an Enterprise Intelligence Assistant.
Use ONLY the facts in the business data and the retrieved enterprise knowledge.
If the information is not present, say so clearly.

Business summary:
- Revenue: ₹{summary['revenue']:,.0f}
- Profit: ₹{summary['profit']:,.0f}
- Orders: {summary['orders']}
- Average order value: ₹{summary['avg_order_value']:,.0f}
- Top product: {summary['top_product']}
- Top category: {summary['top_category']}
- Margin: {summary['margin']:.1f}%

Retrieved knowledge:
{doc_context}

User question:
{question}

Give a concise but actionable answer with business recommendations and cite the document sources when available.
"""


def ask_enterprise_ai(question, summary, docs):
    prompt = build_prompt(question, summary, docs)
    try:
        response = ollama.chat(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
        return response["message"]["content"].strip()
    except Exception as error:
        return f"LLM request failed: {error}"


st.sidebar.title("🏢 Enterprise Intelligence Assistant")
st.sidebar.caption("GenAI analytics + enterprise knowledge retrieval")

uploaded_file = st.sidebar.file_uploader("Upload sales data (CSV or Excel)", type=["csv", "xlsx"])
knowledge_files = st.sidebar.file_uploader(
    "Upload enterprise docs (PDF / TXT / MD)",
    type=["pdf", "txt", "md"],
    accept_multiple_files=True,
)

try:
    if uploaded_file is not None:
        if uploaded_file.name.endswith(".csv"):
            raw_data = pd.read_csv(uploaded_file)
        else:
            raw_data = pd.read_excel(uploaded_file)
        data = standardize_data(raw_data)
        data_source = uploaded_file.name
    else:
        data = standardize_data(create_sample_data())
        data_source = "Built-in demo data"
except Exception as error:
    st.error(f"Could not read your data: {error}")
    st.stop()

data["sentiment"] = data["feedback"].apply(sentiment_label)

if knowledge_files:
    index_knowledge_files(knowledge_files)
    st.sidebar.success(f"Indexed {len(knowledge_files)} document(s) for RAG.")
else:
    st.sidebar.info("No knowledge files uploaded; the assistant still works with business data only.")

st.sidebar.success(f"Using: {data_source}")

min_date = data["date"].min().date()
max_date = data["date"].max().date()

date_range = st.sidebar.date_input(
    "Date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    start_date = end_date = pd.to_datetime(date_range)

categories = st.sidebar.multiselect(
    "Categories",
    sorted(data["category"].unique()),
    default=sorted(data["category"].unique()),
)
channels = st.sidebar.multiselect(
    "Sales channels",
    sorted(data["channel"].unique()),
    default=sorted(data["channel"].unique()),
)

filtered = data[
    (data["date"] >= start_date)
    & (data["date"] <= end_date)
    & (data["category"].isin(categories))
    & (data["channel"].isin(channels))
].copy()

summary = build_summary(filtered)

st.title("Enterprise Intelligence Assistant 🧠")
st.caption("AI-powered operational insights for business performance and enterprise knowledge retrieval.")

overview_tab, assistant_tab, customer_tab, knowledge_tab, data_tab = st.tabs(
    ["Overview", "Ask AI", "Customer Insights", "Knowledge Base", "Data"]
)

with overview_tab:
    st.markdown("### Executive Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Revenue", f"₹{summary['revenue']:,.0f}")
    col2.metric("Profit", f"₹{summary['profit']:,.0f}")
    col3.metric("Orders", f"{summary['orders']:,}")
    col4.metric("Margin", f"{summary['margin']:.1f}%")

    st.markdown("<div class='report-card'>", unsafe_allow_html=True)
    st.markdown(f"**Business snapshot:** Top product is **{summary['top_product']}**, leading category is **{summary['top_category']}**, and average order value is **₹{summary['avg_order_value']:,.0f}**.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("AI-generated insights")
    for insight in build_insights(filtered):
        st.info(insight)

    st.subheader("Recommended actions")
    for recommendation in build_recommendations(filtered):
        st.success(recommendation)

    st.subheader("Revenue trend")
    monthly_sales = filtered.groupby("month", as_index=False)["revenue"].sum()
    st.plotly_chart(
        px.line(
            monthly_sales,
            x="month",
            y="revenue",
            markers=True,
            title="Monthly Revenue",
            labels={"month": "Month", "revenue": "Revenue (₹)"},
        ),
        use_container_width=True,
    )

    left, right = st.columns(2)
    with left:
        category_sales = filtered.groupby("category", as_index=False)["revenue"].sum().sort_values("revenue", ascending=False)
        st.plotly_chart(
            px.bar(
                category_sales,
                x="category",
                y="revenue",
                color="category",
                title="Revenue by Category",
                labels={"revenue": "Revenue (₹)", "category": "Category"},
            ),
            use_container_width=True,
        )
    with right:
        channel_sales = filtered.groupby("channel", as_index=False)["revenue"].sum()
        st.plotly_chart(
            px.pie(
                channel_sales,
                names="channel",
                values="revenue",
                title="Revenue by Channel",
            ),
            use_container_width=True,
        )

with assistant_tab:
    st.subheader("Ask the enterprise AI")
    question = st.text_area(
        "Ask a business or policy question",
        placeholder="Example: Why did sales fall in the last 30 days? What are our top products? What policy applies to refunds?",
        height=120,
    )

    if st.button("Generate answer", type="primary"):
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            docs = get_relevant_docs(question, top_k=5)
            answer = ask_enterprise_ai(question, summary, docs)
            st.markdown("### Answer")
            st.write(answer)

            if docs:
                st.subheader("Retrieved knowledge")
                for doc, meta, _ in docs:
                    with st.expander(f"Source: {meta.get('source', 'unknown')}"):
                        st.write(doc)

with customer_tab:
    st.subheader("Customer sentiment")
    sentiment_counts = filtered["sentiment"].value_counts().rename_axis("sentiment").reset_index(name="count")
    st.plotly_chart(
        px.bar(
            sentiment_counts,
            x="sentiment",
            y="count",
            color="sentiment",
            color_discrete_map={
                "Positive": "#22c55e",
                "Neutral": "#f59e0b",
                "Negative": "#ef4444",
            },
            title="Customer Feedback Sentiment",
        ),
        use_container_width=True,
    )

    st.subheader("Negative feedback")
    negative_feedback = filtered[filtered["sentiment"] == "Negative"][["date", "product", "channel", "feedback"]].sort_values("date", ascending=False)
    if negative_feedback.empty:
        st.success("No negative feedback was found in the selected period.")
    else:
        st.dataframe(negative_feedback, use_container_width=True, hide_index=True)

with knowledge_tab:
    st.subheader("Knowledge base")
    collection = get_collection()
    count = collection.count()
    st.write(f"Indexed chunks: {count}")
    if count == 0:
        st.info("Upload knowledge documents to enable RAG-powered enterprise answers.")
    else:
        sample = collection.get(limit=5, include=["documents", "metadatas"])
        for doc, meta in zip(sample.get("documents", []), sample.get("metadatas", [])):
            with st.expander(f"{meta.get('source', 'knowledge')}"):
                st.write(doc)

with data_tab:
    st.subheader("Prepared data")
    st.write(f"{len(filtered):,} records in the selected filter range.")
    st.dataframe(filtered.sort_values("date", ascending=False), use_container_width=True)
    csv_data = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered data as CSV",
        data=csv_data,
        file_name="enterprise_filtered_data.csv",
        mime="text/csv",
    )

    st.markdown(
        """
        Supported CSV fields: `date`, `product`, `category`, `customer`, `channel`, `quantity`, `unit_price`, `cost`, `feedback`, `order_id`.
        The app also accepts common alternatives such as `order_date`, `qty`, `price`, `product_name`, and `customer_feedback`.
        """
    )