from backend.gemini_client import generate_response


class PaperComparator:

    def __init__(self):
        pass

    def _validate_papers(self, papers):

        if not isinstance(papers, list):
            raise ValueError("Papers must be provided as a list.")

        if len(papers) < 2:
            raise ValueError(
                "At least two research papers are required for comparison."
            )

        for index, paper in enumerate(papers, start=1):

            if not isinstance(paper, dict):
                raise ValueError(
                    f"Paper {index} must be a dictionary."
                )

            required_fields = [
                "document_name",
                "summary"
            ]

            for field in required_fields:
                if not paper.get(field):
                    raise ValueError(
                        f"Paper {index} is missing '{field}'."
                    )

    def _build_comparison_context(self, papers):

        context = []

        for index, paper in enumerate(papers, start=1):

            paper_name = paper["document_name"]
            paper_title = paper.get(
                "document_title",
                "Unknown"
            )

            summary = paper["summary"]

            section_summaries = paper.get(
                "section_summaries",
                []
            )

            paper_context = f"""
PAPER {index}

Document name: {paper_name}
Title: {paper_title}

FULL SUMMARY:
{summary}
"""

            if section_summaries:

                paper_context += "\nSECTION SUMMARIES:\n"

                for section in section_summaries:

                    paper_context += (
                        f"\nPages {section.get('pages', [])}:\n"
                        f"{section.get('summary', '')}\n"
                    )

            context.append(paper_context)

        return "\n\n".join(context)

    def compare_papers(self, papers):

        self._validate_papers(papers)

        comparison_context = self._build_comparison_context(
            papers
        )

        prompt = f"""
You are ARIA, an academic research comparison assistant.

Compare the following research papers carefully.

Use ONLY the information provided below.
Do not invent research methods, results, limitations, or claims.

{comparison_context}

Prepare a structured comparison using these headings:

1. Research Overview
Briefly introduce the research focus of each paper.

2. Research Problem Comparison
Explain the problems addressed by each paper.
Identify similarities and differences.

3. Methodology Comparison
Compare the approaches, techniques, models, and systems used.

4. Key Findings Comparison
Compare the major findings and reported results.
Do not invent numerical results.

5. Limitations
Mention limitations only when they are explicitly stated
or clearly supported by the provided summaries.
If limitations are not available, say so.

6. Research Gaps
Identify possible gaps by comparing the papers.
Clearly distinguish inferred research gaps from limitations
explicitly stated by the authors.

7. Future Research Directions
Suggest reasonable future research directions based on
the identified gaps. Label these as suggestions, not facts
reported by the authors.

8. Overall Comparison
Provide a concise conclusion explaining how the papers
relate to one another.

Use the actual document names when referring to papers.
Be specific, academically clear, and avoid unsupported claims.
"""

        comparison = generate_response(
            prompt,
            temperature=0.2,
            max_output_tokens=2500
        )

        return {
            "paper_count": len(papers),
            "papers": [
                {
                    "document_name": paper["document_name"],
                    "document_title": paper.get(
                        "document_title",
                        "Unknown"
                    ),
                    "total_pages": paper.get(
                        "total_pages",
                        0
                    )
                }
                for paper in papers
            ],
            "comparison": comparison
        }