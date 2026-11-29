# Review worksheet: eight synthetic golden questions

The audit (`python eval/run_eval.py --audit-golden --golden eval/golden.jsonl`) needs eight
synthetic questions approved by a person. This sheet lists the eight, the answer and page the
golden set expects, and a place to record what the source says. Pages are PHYSICAL PDF pages
(web pages count as page 1). Approval itself is recorded in `eval/golden.jsonl` by the reviewer,
not in this file.

| Id | Question | Expected answer | Source and physical page | Status |
| --- | --- | --- | --- | --- |
| b03 | What percentage of tuition is refunded up to the tenth day of classes? | 100% | fee-structure-page.html, 1 | match, p1: refund table row "Upto 10th day of commencement of classes" is "100% Fee Refund"; the table says fee, and policy item 3 ties tuition refunds to HEC guidelines |
| b04 | What is the one-time university admission fee? | Rs. 30,000 | fee-structure-page.html, 1 | match, p1: "Admission Fee of Rs 30,000 is payable once at the time of admission" |
| b09 | How many grade points is a B+ worth? | 3.33 | grading-page.html, 1 | match, p1: grading table row B+ is 3.33 (the page repeats the table) |
| b15 | What is the campus transfer fee? | Rs. 5,000 | fee-structure-page.html, 1 | match, p1: "Campus Transfer Fee" is Rs. 5,000 |
| b18 | How much is the refundable security deposit paid at admission? | Rs. 20,000 | fee-structure-page.html, 1 | match, p1: "refundable security deposit of Rs 20,000" payable at admission |
| b01 | What minimum CGPA keeps an undergraduate off academic warning? | 2.00 | academic-rules-handbook-jun-2026.pdf, 24 | match, PDF p24: rule 5.4 "Minimum CGPA required to avoid academic warning is 2.00" |
| b05 | Is the fee refunded for a withdrawn course? | not refunded | academic-rules-handbook-jun-2026.pdf, 22 | match, PDF p22: rule 4.22 "Fee is not refunded for a withdrawn course" |
| b12 | What is the deadline to withdraw from a course under the current academic rules? | last day of makeup week | academic-rules-handbook-jun-2026.pdf, 23 | match, PDF p23: rule 4.25, deadline is the last day of the makeup week of every semester |

To check a PDF page: `pdftotext -f N -l N -layout corpus/raw/<file>.pdf -`. Web pages are the
saved HTML files in `corpus/raw/`.

## Result of the source check (corpus verified against the manifest, 6 of 6 hashes match)

All eight questions match their expected answer and page. No replacement question is needed.
Only b03 carries a caveat: the refund table is headed "Percentage of Fee", not "tuition", so
the question's word "tuition" rests on policy item 3 of the same section. The reviewer should
decide whether that wording is acceptable.

## Which page does rule 4.25 start on

Rule 4.25 starts on physical page 23 (line 3 of the page). `grep "4.25"` over pages 21 to 25
matches page 23 only; page 22 does not contain it. Page 22 holds rules 4.20 to 4.24, including
4.22 (the answer to b05).

I ran the indexer's own extract, clean and chunk code on this PDF with CHUNK_SIZE 300 and
CHUNK_OVERLAP 40 (the ConfigMap values). One chunk, `academic-rules-handbook-jun-2026-0024`,
under the section "Withdrawal from a Course", begins at rule 4.22 and contains rule 4.25. Its
`page` tag is 22. Hypothesis (a) is confirmed for this rule: the chunk is tagged with the page
where it starts, so an answer that cites that chunk says page 22 although rule 4.25 is on page
23. No chunk tagged 23 contains rule 4.25.

Hypothesis (b) is confirmed for the same case: b12 and team-direct-01 have gold page 23, and the
only chunk holding the rule is tagged 22, so exact-page matching cannot count it as a hit. Other
rules that sit in a chunk which starts on an earlier page may be affected the same way; I checked
only rule 4.25.

Two limits on this check: pages 1 and 2 of the handbook are image-only and need OCR, which is
not installed here, so I replaced OCR with an empty string for this test. That does not change
the text or page tags of pages 22 to 24, but the chunk numbering before the cover pages could
differ from the cluster's index.
