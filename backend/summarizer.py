
from backend.gemini_client import generate_response


class PaperSummarizer:

    def __init__(self, max_section_chars=12000):

        if max_section_chars <= 0:
            raise ValueError("Section size must be positive.")

        self.max_section_chars = max_section_chars

    def _build_sections(self, pages):
        """
        Divide paper text into manageable sections
        while preserving original PDF page references.
        """

        sections = []
        current_section = ""
        current_pages = []

        for page in pages:

            page_number = page["page_number"]
            text = page["text"].strip()

            if not text:
                continue

            # Split unusually long pages if necessary
            for start in range(0, len(text), self.max_section_chars):

                page_part = text[
                    start:start + self.max_section_chars
                ]

                page_content = (
                    f"\n[PDF PAGE {page_number}]\n"
                    f"{page_part}\n"
                )

                if (
                    current_section
                    and len(current_section) + len(page_content)
                    > self.max_section_chars
                ):
                    sections.append({
                        "text": current_section,
                        "pages": sorted(set(current_pages))
                    })

                    current_section = ""
                    current_pages = []

                current_section += page_content
                current_pages.append(page_number)

        if current_section:
            sections.append({
                "text": current_section,
                "pages": sorted(set(current_pages))
            })

        return sections

    def summarize_document(self, document):
        """
        Generate a comprehensive summary of a research paper
        using hierarchical summarization.
        """

        if not isinstance(document, dict):
            raise ValueError("Invalid document.")

        pages = document.get("pages", [])

        if not pages:
            raise ValueError("Document contains no extracted pages.")

        sections = self._build_sections(pages)

        if not sections:
            raise ValueError("No text available for summarization.")

        section_summaries = []

        # Stage 1: Summarize individual sections
        for index, section in enumerate(sections, start=1):

            prompt = f"""
You are ARIA, an academic research assistant.

Summarize the following section of a research paper.

PAPER TITLE:
{document.get("document_title", "Unknown")}

SECTION:
{index} of {len(sections)}

SOURCE PAGES:
{section["pages"]}

RESEARCH PAPER CONTENT:
{section["text"]}

Instructions:
1. Identify the important technical information.
2. Explain the research problem, methods and findings
   wherever they appear in this section.
3. Preserve important technical terms and results.
4. Do not invent information.
5. Do not assume that this section represents the entire paper.
6. Mention when a detail is not provided in this section.
7. Keep the summary concise but informative.
"""

            section_summary = generate_response(
                prompt,
                temperature=0.2,
                max_output_tokens=1200
            )

            section_summaries.append({
                "section": index,
                "pages": section["pages"],
                "summary": section_summary
            })

        # Stage 2: Combine section summaries
        combined_summaries = "\n\n".join(
            f"""
SECTION {item["section"]}
SOURCE PAGES: {item["pages"]}
SUMMARY:
{item["summary"]}
"""
            for item in section_summaries
        )

        final_prompt = f"""
You are ARIA, an academic research assistant.

Prepare a comprehensive research-paper summary using
the section summaries provided below.

PAPER TITLE:
{document.get("document_title", "Unknown")}

PAPER AUTHOR:
{document.get("document_author", "Unknown")}

SECTION SUMMARIES:
{combined_summaries}

Organize the final summary under these headings:

1. Research Overview
2. Research Problem
3. Proposed Methodology
4. Key Findings
5. Conclusion
6. Limitations

Important rules:

- Use only information supported by the section summaries.
- Do not invent experimental results or statistics.
- Do not assume limitations that the authors did not mention.
- Under Limitations, state that they were not clearly identified
  if the available summaries do not establish them.
- Clearly distinguish the authors' findings from your explanation.
- Write in clear academic language.
- Avoid repeating the same information.
"""

        final_summary = generate_response(
            final_prompt,
            temperature=0.2,
            max_output_tokens=2048
        )

        return {
            "document_name": document["document_name"],
            "document_title": document.get(
                "document_title", "Unknown"
            ),
            "total_pages": document["total_pages"],
            "summary": final_summary,
            "section_summaries": section_summaries,
            "source_pages": sorted({
                page
                for section in section_summaries
                for page in section["pages"]
            })
        }
