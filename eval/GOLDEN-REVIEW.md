# Review worksheet: eight synthetic golden questions

The audit (`python eval/run_eval.py --audit-golden --golden eval/golden.jsonl`) needs eight
synthetic questions approved by a person. This sheet lists the eight, the answer and page the
golden set expects, and a place to record what the source says. Pages are PHYSICAL PDF pages
(web pages count as page 1). Approval itself is recorded in `eval/golden.jsonl` by the reviewer,
not in this file.

| Id | Question | Expected answer | Source and physical page | Status |
| --- | --- | --- | --- | --- |
| b03 | What percentage of tuition is refunded up to the tenth day of classes? | 100% | fee-structure-page.html, 1 | not yet checked |
| b04 | What is the one-time university admission fee? | Rs. 30,000 | fee-structure-page.html, 1 | not yet checked |
| b09 | How many grade points is a B+ worth? | 3.33 | grading-page.html, 1 | not yet checked |
| b15 | What is the campus transfer fee? | Rs. 5,000 | fee-structure-page.html, 1 | not yet checked |
| b18 | How much is the refundable security deposit paid at admission? | Rs. 20,000 | fee-structure-page.html, 1 | not yet checked |
| b01 | What minimum CGPA keeps an undergraduate off academic warning? | 2.00 | academic-rules-handbook-jun-2026.pdf, 24 | not yet checked |
| b05 | Is the fee refunded for a withdrawn course? | not refunded | academic-rules-handbook-jun-2026.pdf, 22 | not yet checked |
| b12 | What is the deadline to withdraw from a course under the current academic rules? | last day of makeup week | academic-rules-handbook-jun-2026.pdf, 23 | not yet checked |

To check a PDF page: `pdftotext -f N -l N -layout corpus/raw/<file>.pdf -`. Web pages are the
saved HTML files in `corpus/raw/`.
