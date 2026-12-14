# What the agent can know about itself

A first-person reply is easy to generate. This implementation tests whether the information in the reply was available to the agent, whether it changes when we change a cause, and whether that information affects later behavior.

## Two different forecasts

[Kadavath et al., Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221) distinguish estimating the probability of knowing an answer before trying from estimating whether a proposed answer is true. Here a small local monitor uses operator feedback for both predictions. It has no access to language-model internals or correct answers at prediction time.

* **Before answering**, a fixed task classifier uses the visible words of the question. For each category the agent maintains the number of prior grades, the number correct and a running squared prediction error. The next predictive mean is `(correct + 1) / (graded + 2)`. With no grades the neutral prior is 0.5 and the spoken report explicitly says there is no track record. A question can be misclassified. A category estimate is a coarse prior for a new problem.
* **After answering**, the existing answer monitor forecasts from previous outcomes of that method and kind of evidence. A checked calculation, a translation into a formal problem and two models agreeing have different histories. A new method has no measured confidence. [Manakul et al., SelfCheckGPT](https://arxiv.org/abs/2303.08896) motivate consistency tests. Two generated answers can share an error, so even repeated agreement requires an independent grade.
* **After a correctness grade**, the squared error is computed with the saved forecast. Only then do counts change. A review gets its own record. A preference reward can change action weights but never marks an answer correct. A late worker response for an older question cannot take the latest grade.

The last twelve graded attempts keep a question excerpt, time, task, method, both forecasts and the verdict. Longer-term statistics have fixed keys. They survive compaction. The language cortex gets aggregate counts and the forecast for the relevant category. It does not receive a list of all the previous mistakes. Local saved states contain plaintext question excerpts.

## Interventions

Run `cargo test --locked --test self_model` and `target/release/brain stream < scripts/self.jsonl`.

1. Feed two inaccurate factual answers. Transfer only the learned skill record to a fresh brain. Hold arousal, control, energy, the general error trace and all other inputs constant. A low estimate with at least two grades raises the difficulty by 0.36. On “Where is Lima?” it raises the allocation to two passes. An arithmetic question in another category keeps its original budget. An explicit quick request still gets one short pass. The test checks allocation, not the accuracy of an unconnected language model.
2. Add an internal-to-reflect link, choose an action and remove the link. The agent retains the decision-time score and reports the winning preference when link contributions are subtracted. The original preferred action agrees with a fresh run from the same starting point without that link. This is a counterfactual about immediate policy scores only. Ties retain the observed ranking. The LLM can select another permitted action. A compulsory gate gives its reason with no invented runner-up.
3. Ask about a decision while an answer awaits grading. The self-report leaves time, memory and eligibility unchanged. Suppress reporting or put the agent to sleep. The report contains no episode or prior question. The separate inspection API still gives a human operator access to the simulation.
4. Deliver two model responses out of order and grade only the current one. Grade a first attempt wrong and a review correct in another trial. The original record stays wrong.
5. Compare a forecast of bodily change with the later observation. The report can name the largest recent discrepancy if the forward model is enabled. This is a measurement of the simulated body.

The mechanism supports tests of metacognitive access, adaptive effort and error attribution. It cannot establish that a system experiences its first-person descriptions.
