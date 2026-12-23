# Claims: what the thesis can say

One row per claim, with the evidence for and against it. R.. = row in `docs/results.md`.
Ruben approved the wording of C01 to C19 on 18 December 2026 (then sections 1 to 3 of this file, "Can say", "Can say with the
limit in the same sentence" and "Cannot say", written 14 December). On 23 December the lists became this table;
the wording is the same. What was added that day is marked *(23 Dec)* and is **not yet approved**.

**Status**
- **supported**: can be written as it stands.
- **with limit**: only with the limit in the same sentence.
- **not supported**: do not write it.
- **open**: evidence is missing or Ruben has not decided.

Everything comes from cross-validation on the 12 open boxes, 305 fruit. **ST** = the sealed test can still confirm or weaken it.
"Latent" is the primary row: height-radius mean + SD, EPO, 2 LVs.

| ID | Claim | Evidence for | Evidence against, or limit | Status |
|---|---|---|---|---|
| C01 | Browning of grade 2 and 3 is detectable from the frozen latent; grade 1 only weakly | R17: 0.68, 0.94, 0.99 against healthy fruit, without cavity | R17: grade 2 rests on 18 fruit; see C08 | supported, ST |
| C02 | Non-consumable fruit are detected well in boxes the model has not seen | R03: 0.971 (0.962 to 0.980) | LVs chosen on the same curves, so slightly optimistic. *(23 Dec)* The mean + SD row was found by looking, after the earlier rows had been seen (`docs/methods_plsda.md` section 13): the sealed boxes must test it | supported, ST |
| C03 | Training the encoder on pears adds information | R14: +0.100 (+0.061 to +0.159) over a random encoder | *(23 Dec)* the charter lists this row as dropped, see `docs/decisions.md`. Not in the sealed test | supported |
| C04 | How the latent is summarised matters more than which classifier is used | R09 against R03: 0.906 and 0.971; R29: other classifiers never clearly better | *(23 Dec)* R07: with the ring means alone 0.946, so part of the gain is the SD, and that row was found by looking (see C02) | supported |
| C05 | No label information leaks through the folds | R22: 0.505 with shuffled labels; `tests/test_thesis_validity.py` | none found | supported |
| C06 | The latent detects bad fruit at least about as well as the CT it was made from | R13: +0.019 (−0.002 to +0.044) against CT 128³ | no clear difference | with limit, ST |
| C07 | The latent is as good as Med3D | R04: +0.002 (−0.015 to +0.031) | no difference shown, which is not proof that they are equal | with limit, ST |
| C08 | Grade 2 browning is detected | R17: 0.94 (0.88 to 0.98) | only 18 fruit without cavity | with limit, ST |
| C09 | The score is not just fruit size | R03: 0.971; R33: size alone 0.79 | R32: the score still follows real volume in healthy fruit (+0.36). *(23 Dec)* size alone is 0.79 on both 315 and 305 fruit | with limit |
| C10 | The ranking carries over to another season, the cut-off does not | R34: AUC 0.997, but 10 of 32 good fruit called bad | 61 fruit, almost only grade 0 and 3, storage and grade mixed up; cause unknown | with limit, ST (part B) |
| C11 | The result does not hang on the exclusions | R23: 0.959 with all 346 fruit; R25: 0.961 with E04 and H01 | the exclusions add about 0.01; the second cut check and the question about E21 both started from misclassified fruit; Hugo says E04 and H01 seem rotten | with limit |
| C12 | The EPO removes the link with the stretch | R32: +0.20 to +0.05 (−0.14 to +0.23) | the AUC hardly changes (R11: +0.002). *(23 Dec)* The interval still allows a link up to +0.23. Med3D has no EPO in the final rows and does follow the stretch (R56: −0.42); with EPO the link goes to −0.10 and the AUC to 0.960 (R59), so the tie with the latent does not depend on it | with limit |
| C13 | "Latent space is all you need" | R03 | R04: ties with Med3D; R05: 10 simple features come close (+0.012, −0.002 to +0.032) | not supported |
| C14 | "The latent is the best model" | R03: highest AUC | a tie is not a win; it is called primary because it is the subject and has a decoder | not supported |
| C15 | "The model recognises browning" | R17 | R19: it finds bad fruit, but hardly tells browning from cavity: 0.80, against 0.93 for the share of air alone | not supported |
| C16 | "Grade 1 can be detected" | R17: 0.68 (0.60 to 0.77), above 0.5 | too weak to sort on; R20: a model trained for grade 1 does no better (0.66) | not supported |
| C17 | "The encoder loses grade 1 browning" | *(23 Dec)* R46: the CT spread separates grade 1 (0.82), the same spread in the latent does not (0.50); 315 fruit. R21: CT 128³ is 0.04 to 0.06 higher, both intervals contain 0, which does not prove that there is no loss. The 0.82 is mostly air around the seeds (without air 0.61), not browned tissue | R21: with the same features the CT does no better (0.67 to 0.74), so the loss cannot be placed in the encoder | not supported |
| C18 | "It works on any season or orchard" | R34 | one season fitted, 12 orchards | not supported |
| C19 | A reason for the shift in 2425 | none | harvest, storage, stalk and grid filling go together | not supported |
| C20 | *(23 Dec)* The reconstruction keeps the darkening of the browned core | R02: 0.96 to 1.01 for grade 2 and 3 | grade 1 is uncertain (0.53 to 0.97); mean over the core, says nothing about small spots | open: for Ruben to approve |
| C21 | A ResNet-18 trained on the same fruit does not beat the latent | R57: on the same partition the latent is 0.011 to 0.048 higher | the intervals of three of the six runs contain 0, seeds 369 and 370 among them: no difference shown, which does not prove the two equal. One partition, 12 boxes | open, ST |
| C22 | An edit along the pattern turns more healthy pears bad for Med3D than an edit along w | R47: 73 % against 43 % | R49: equally close to real bad pears; R52: the CT hardly darkens; R53: the control also flips some pears; one judge (R54) | open: result read with Ruben on 18 December, not approved as a claim |
| C23 | The edited pears look like real browned pears | none | the blind look was not done | open |
| C24 | Hugo's generated pears carry real defects | none | R55: 31 % are noisy; work paused | open |

## Notes with the approval of 18 December 2026

- Title: stays "Latent space is all you need?" (Ruben, 14 December 2026); the thesis answers the question with no.
- ResNet-18 (C21) and the full counterfactual set (C22) were not claims yet on that date. Pilot: "readable but not
  writable at normal strength" (`docs/methods_counterfactuals.md` section 12).
- Hugo sent the 2425 sizes on 16 December (`measurement_2425.xlsx`), so "original lengths of 2425" can now be checked.
- E21 was corrected to healthy by Hugo from the original radiograph; with the grade of the file the AUC is 0.968 (R26).

**Optional, not planned (C10).** The 2425 cut-off shift could get a discussion paragraph with two checks that are possible now:
(1) do the good 2425 fruit that score too high follow stretch or real size (Hugo's sizes, also checks the EPO
assumption for 2425); (2) does the 2425 shift fall outside the spread between the 2526 boxes. Storage against season can
only be separated if Hugo says which 2425 fruit were stored.
