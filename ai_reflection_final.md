# AI Reflection Phase II

## AI-aided pair
Christian Maria Loy, k51819883
Klara Balić, k0773343

Full AI interaction log: [ai-interactions/phase2](ai-interactions/phase2/README.md)

## How we used the AI
We worked with Claude through all of Phase II. It turned our Phase I findings into five hypotheses (H1–H5), each with tests and an "if true / if false" column. It built and debugged the Kaggle notebook and read the results of both runs. It also critiqued its own test designs ([001](ai-interactions/phase2/01_hyp_primer.md), [002](ai-interactions/phase2/02_hyp_tests_doc.md), [004](ai-interactions/phase2/04_nb_build.md)). In Lab 03 terms we used it mostly to steer the investigation, design and implement, critique, and interpret.

## Observed failure patterns

* **Confident first answers that did not hold up:** At medium effort, the first answer on splitting H5 had three errors. It made a wrong claim about our own Phase I evidence, proposed a "causal" test that adds nothing for a linear head, and used a grouping that was too clean. We only found these because we asked for a second review ([003](ai-interactions/phase2/03_hyp_h5_split.md)). Later, from the head weights alone, the AI concluded that the "97 % shared" age push comes from age, not from the head. A null test showed that two random healthy images are already 73 % shared ([012](ai-interactions/phase2/12_fu_h2_test2b_setup.md), [013](ai-interactions/phase2/13_fu_h2_test2b_analysis.md)).

* **Headlines stronger than the evidence:** The run-1 summary gave a verdict for H4 that the AI's own per-test table did not support ([006](ai-interactions/phase2/06_run1_analysis.md)). The draft H2 slide said that removing the shared part "explains almost all" extra false alarms. That removal follows directly from the 97 % and is not separate proof. The AI named this limit only after we asked ([010](ai-interactions/phase2/10_run2_analysis.md), [011](ai-interactions/phase2/11_fu_h2_obvious.md)).

* **Changes made without checking the source:** The AI changed the expected outcome of H1 test 1 in the notebook and called the doc's wording "sloppy", without reading the doc the test came from. The doc had a clear reason, and we put its wording back ([009](ai-interactions/phase2/09_run2_h1_test1.md)).

* **Errors in the method, not in the code:** In run 1, H2 used the age probe's readout weights instead of the direction in which the features move with age. That produced a clean-looking negative result ("age is stored but not used") that was really a built-in artefact ([007](ai-interactions/phase2/07_run1_h2_error.md)). Other examples: IG failed its sanity check, a statistic was not centred, and the null baseline of H3 test 5 was built wrongly ([006](ai-interactions/phase2/06_run1_analysis.md), [010](ai-interactions/phase2/10_run2_analysis.md)). In every case the code ran and the numbers looked plausible.

* **"Tested" only meant "it runs":** The AI tested the notebook locally on about 100 images. That caught crashes, but not a file search that walked all ~335k images on Kaggle (40 minutes lost). It also missed tagging sheets that showed a heatmap without the X-ray underneath ([005](ai-interactions/phase2/05_nb_hanging_cell.md), [008](ai-interactions/phase2/08_run2_setup.md)).

* **Too much output to check:** Five hypotheses, about 25 tests and two runs gave far more results than we could verify. Every answer came with many numbers and caveats, and we had to dig for the parts that mattered. The AI's scope warning was partly right: H4 and H5 never got the same checking as H1–H3 ([002](ai-interactions/phase2/02_hyp_tests_doc.md), [010](ai-interactions/phase2/10_run2_analysis.md)).

## Where the AI helped most

* **Planning:** It turned every Phase I finding into a testable hypothesis and wrote down beforehand what would count as support.
* **Facts from the model code:** It showed that the head is one linear layer, so CAM and the split of each logit are exact. That shaped our whole analysis ([001](ai-interactions/phase2/01_hyp_primer.md)).
* **Implementation:** It built the full notebook and its second version, and wrote a follow-up cell that we pasted into the running Kaggle session.
* **Following up on a surprise:** In run 1, a shorter feature vector went with more "yes", the opposite of our prediction. The AI turned this into a new test, which gave our main H1 finding: false alarms come from missing "normal" evidence, not extra "sick" evidence ([006](ai-interactions/phase2/06_run1_analysis.md), [010](ai-interactions/phase2/10_run2_analysis.md)). Later it found the same mechanism for age ([013](ai-interactions/phase2/13_fu_h2_test2b_analysis.md)).
* **Finding its own errors when it re-read results:** Many of the errors above were found by the AI itself, but only when it read the outputs, not when it wrote the code.

## Where human intervention mattered

* Asking for a second, slower review of an answer that sounded convincing ([003](ai-interactions/phase2/03_hyp_h5_split.md)).
* Knowing our doc's reasoning well enough to reject a change ([009](ai-interactions/phase2/09_run2_h1_test1.md)).
* Asking "isn't that obvious from Phase I?" and "perhaps it is the head again?". Both questions led to corrections, and the second one led to the new H2 finding ([011](ai-interactions/phase2/11_fu_h2_obvious.md), [012](ai-interactions/phase2/12_fu_h2_test2b_setup.md)).
* Deciding the scope: which hypotheses to keep, which results go on the slides, and which follow-ups to drop.

## Emerging best practices

* **Decide what counts as support before running anything:** Every test had an "if true / if false" column. The predicted groups were fixed in the notebook before the run, and the AI wrote down how to read a new test before we saw the number.
* **Ask for a null comparison for every striking number:** Shuffled ages, random channel sets and random pairs of healthy images. A cosine of 0.64 sounds high until chance gives 0.61.
* **Make the AI read the source first:** After entry 009 our rule was that before answering a question about the analysis, the AI has to check the notebook code and the doc.
* **Use the highest effort setting, and get a second review for important answers:** Fast answers were the ones that needed correcting.
* **Read the per-test results, not only the summary.**
* **Ask whether a result is new:** Compare every Phase II result with what Phase I already showed.
* **After every run, let the AI re-read its own outputs:** A local test only shows that the code runs.
* **Keep human checks independent of the model:** The drain-tagging sheets show plain X-rays, without CAM and without the model's score.
* **Keep one working document as the reference:** Notebook sections and test numbers follow the doc, and the AI marks every change it makes to it (a Word file with a comment at each change).

## How our way of working changed
At the start we let the AI propose a lot: the hypotheses, the techniques and the notebook. After the first errors (003, 006, 007, 009) we changed how we worked. We raised the effort to high, made the AI check the doc and code before answering, and demanded null tests. Towards the end we asked the critical questions, and the AI's main job was to test its own earlier claims (011–013).

## Used models
* Claude Opus 5.5 (`claude-opus-5-5`) in Claude Code: hypotheses, notebook code, debugging, reading results. Effort setting medium at the start, high from 2 Dec on.
* Claude Docs: our working doc "Phase II: Hypotheses × Techniques".

## Full group reflection on GenAI vs human only
Full group reflection can be found [here](reflection_on_GenAI_usage_final.md)
