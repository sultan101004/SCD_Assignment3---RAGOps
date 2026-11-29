# Hand-labelling the faithfulness sample

`faithfulness-labels.jsonl` holds 8 answers from run 1 (seed 42), chosen at random from the
answers the judge scored. Each line has the question, the answer and the passages the answer
was written from (only passages at or above the 0.70 relevance floor). The judge's verdict is
left out on purpose so that it does not influence you.

For each line:

1. Read the answer, then the passages.
2. Set `human_label` to "supported" if every claim in the answer (numbers, dates, conditions)
   is stated in the passages, or "unsupported" if any claim is missing from them or
   contradicts them.
3. Set `labeller` to your name. Add a short `note` if the call was close.

Leave no line with `human_label` or `labeller` empty: `agree` refuses incomplete labels.

Then compare with the judge:

    python eval/faithfulness.py agree --judged eval/results/part-b-faithfulness-20261128T184952Z.json --labels eval/results/faithfulness-labels.jsonl

It prints the number labelled, percent agreement, Cohen's kappa and the ids where you and the
judge disagree. With only 8 labels the kappa is very uncertain; report it with that caveat.
