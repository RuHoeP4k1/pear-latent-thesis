# Note — Alignment between representations: where it could add perspective (2 December 2026)

Status: a method note, not a decision record and not part of the plan. Decisions are in
`CHARTER.md`. Nothing here runs unless Ruben and Hugo decide so, after the core study.
Evidence labels as in the other notes: read = read in full by Claude in this project.

## Source

Cheng, Liu, Yau, Ré, "Plato's Key", Hazy Research blog, 25 November 2026 (read; no paper yet).
They map hidden states from one text language model into another with a centring, an orthogonal
rotation (singular value decomposition) and one global scale, fitted in closed form on fewer than
5,000 paired examples. Success is measured by function (does the receiving model then give the
donor's answer), with random and shuffled rotations as the null. They tested text models only;
other modalities are listed as future work. For this thesis it is a motivation, not evidence:
nothing in it shows that 3D CT encoders behave the same way.

## Where it adds perspective

Background: on `binary_23` the first PLS-DA rows gave an area under the curve of 0.958 for Med3D,
0.938 for tissue features, 0.887 for Hugo's latent (full grid) and 0.839 for the CT averaged to
32³ (runs of 2 and 3 November 2026). After EPO on the measured stretch factor, the final latent
row (height-radius mean + SD, 2 latent variables) reaches 0.958 (0.946 to 0.968), level with
Med3D (27 November 2026, `HANDOFF.md`; methods sections 20 to 23). So there is no longer a
performance gap to explain. The open question is whether two representations with the same
score use the same information. Two questions follow from the alignment idea.

### 1. What do the representations share?

Question: is the part that latent, CT 32³ and Med3D have in common mostly fruit size and shape,
with the defect information in the part they do not share?

How:
- Same fruit in every representation. Each one is reduced to its first k principal component
  scores inside the training boxes (k about 10 to 30, well below the number of fruit). Without that
  step, a rotation fitted on 315 fruit in thousands of dimensions is only defined in the space the
  training fruit span, and is arbitrary for a new fruit.
- Similarity between two representations: linear centred kernel alignment (CKA) and the
  Procrustes residual after rotation and scale.
- Null: the same numbers after shuffling which fruit is paired with which. Interval: a bootstrap
  over whole boxes.
- Repeat after removing size and the stretch factor with EPO (external parameter
  orthogonalisation, `docs/methods_plsda.md` section 17). If the similarity drops sharply,
  the shared part was mostly size and shape.

### 2. Do the latent and Med3D reach 0.958 with the same information?

Question: is the defect direction of one representation recoverable from the other by a rotation
and a scale alone? If yes, the two encoders carry the same defect information in a rotated form.
If no, they reach the same score by different routes (for example one by cavity contrast, the
other by size-related risk), which the split by cause should show.

How (stitching):
- Fit the PLS-DA on the Med3D scores of the training boxes and freeze it.
- Fit the rotation and scale from latent scores to Med3D scores on the same training boxes
  (`pearlatent.splits`, `assert_no_group_leakage`, as for any model).
- Map the latent scores of the held-out boxes into Med3D space and apply the frozen model.
- Compare these out-of-fold predictions with the latent's own PLS-DA, paired on the same fruit,
  split by cause (browning only, cavity only, both).

- Use the final rows on both sides (latent height-radius mean + SD with the stretch EPO; Med3D),
  so both start from 0.958.

Reading: if the stitched predictions stay close to 0.958 and agree fruit by fruit with Med3D's
own, the two share the defect information. If they drop, each encoder uses information the other
does not hold in the same form. A rotation is a strict test. A failure does not show that the information is absent
in a form a more flexible map could recover.

## Limits

- 315 open fruit without faulty volumes: the rotation needs the reduction to k components, and
  the result can depend on k. Report it for a few values of k, chosen before looking.
- The ResNet-18 is not a fair partner for question 1: its features are trained on the labels and
  differ per fold.
- Cost: every input is already saved; minutes on the laptop.
