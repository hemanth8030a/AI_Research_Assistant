
import streamlit as st

from config import GROQ_API_KEY
from agents.research_agent import conduct_research
from utils.pdf_generator import generate_pdf


# Page configuration
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide"
)


# Application heading
st.title("🔬 AI Research Assistant")

st.write(
    "An Agentic AI application that researches topics "
    "using Google Search and Google Gemini."
)

st.divider()


# Check API configuration
if not GROQ_API_KEY:
    st.error(
        "GROQ API key is missing. "
        "Please configure your .env file."
    )
    st.stop()


# Research input
st.subheader("Enter your research topic")

with st.form("research_form"):

    topic = st.text_area(
        "Research topic",
        placeholder=(
            "Example: Applications of Agentic AI "
            "in healthcare"
        ),
        height=120
    )

    depth = st.selectbox(
        "Research depth",
        ["Brief", "Standard", "Detailed"]
    )

    submitted = st.form_submit_button(
        "🚀 Start Research",
        use_container_width=True
    )


# Execute research
if submitted:

    if not topic.strip():

        st.warning("Please enter a research topic.")

    else:

        try:

            with st.spinner(
                "AI agent is researching your topic..."
            ):

                report, citations = conduct_research(
                    topic,
                    depth
                )

                st.session_state["report"] = report
                st.session_state["citations"] = citations
                st.session_state["topic"] = topic

        except Exception as error:

            st.error(f"Research failed: {error}")


# Display report
if "report" in st.session_state:

    st.divider()

    st.subheader("📄 Research Report")

    st.markdown(
        st.session_state["report"]
    )

    # Display citations
    st.subheader("🔗 Research Sources")

    citations = st.session_state["citations"]

    if citations:

        for index, source in enumerate(citations):

            st.markdown(
                f"{index + 1}. "
                f"[{source['title']}]({source['url']})"
            )

    else:

        st.warning(
            "No source citations were returned. "
            "Do not treat unsupported claims as verified."
        )

    # Generate downloadable reports
    pdf_data = generate_pdf(
        st.session_state["report"],
        citations
    )

    markdown_data = st.session_state["report"]

    st.divider()

    st.subheader("⬇️ Download Research Report")

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            label="Download PDF",
            data=pdf_data,
            file_name="research_report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

    with col2:

        st.download_button(
            label="Download Markdown",
            data=markdown_data,
            file_name="research_report.md",
            mime="text/markdown",
            use_container_width=True
        )
