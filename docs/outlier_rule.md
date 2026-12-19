# Rule for excluding faulty volumes

Written 23 October 2026. Status: **principle approved by Ruben on 23 October 2026**, as written
below. The decision per fruit is Ruben's and is recorded in `derived/volume_decisions.csv`
(outside git, section 6). Decisions on the open fruit made on 26 October 2026 (section 9).

## 1. What is excluded, and what is not

A volume is excluded when **the volume is faulty**, never because the fruit is defective. The
argument: a sorting line would reject a fruit whose measurement failed or whose shape it cannot
handle, but a model for internal browning must keep every real fruit, however damaged inside.

Excluded (judged by eye on the CT slices):

| Code | Meaning | How it looks |
|---|---|---|
| `missing_part` | Part of the fruit is not in the volume, anywhere, including only the tip of the neck (Ruben, 23 October 2026: a cut-off neck is a faulty measurement too) | a straight, often oblique, cut through the fruit; a half-disc cross-section; a flat end of the neck where the fruit should taper towards the stalk |
| `preprocessing` | The measurement or the preprocessing (alignment, rescaling to 128 voxels, intensity scaling) went wrong | the fruit is deformed in a way a real pear is not (Ruben, 26 October 2026: 2526_L26, L29, N29); the fruit fills a clearly smaller part of the grid than other fruit because a stray object was counted in its length; or the whole fruit is clearly darker or brighter than the others because one bright voxel outside the fruit set the maximum of the min-max scaling |

Not excluded:

- an odd but real shape (curved, banana-like, very long or very round);
- internal browning or cavities of any size (in 2425 the suboptimal-storage fruit are flagged
  by the screen of section 2 because of their large cavities; they stay in);
- a fruit that is only far from the others in a score plot, with nothing visibly wrong;
- a volume that is darker or brighter than the others while the fruit itself looks normal
  (Ruben, 23 October 2026: 2526_C03, I03, L03 and N15 stay in). Intensity alone is therefore
  not a reason to exclude; `preprocessing` is used only for a failure that changes the fruit in
  the grid.

## 2. How candidates are found

Three routes, so that a fault is not missed because the screen happens not to flag it.

1. **Screen** (notebook 05, sections 7 and 8). Principal component analysis (PCA) of the latent,
   all 32,768 cells, mean-centred, not scaled, exact solver, fitted on the 346 open 2526 fruit
   (the 87 fruit of the test boxes are sealed and not in the fit). A = 13 components (the elbow
   of the scree plot, read by Ruben on 21 October 2026). Hotelling T² with the limit
   A(n − 1)/(n − A) · F(A, n − A) and the Q residual with the limit of Box (1954) as used by
   Nomikos and MacGregor (1995), both at 99 %. A fruit beyond **either** limit is a candidate.
2. **Contact sheet** (notebook 05, section 9). Two slices through the centre of the body of
   **every** open fruit (the 346 open 2526 fruit and Hugo's 66 validation fruit), shown without
   any label, in a fixed order (by fruit identifier). Ruben looks through all of them once.

3. **Flat-face screen** (added 23 October 2026). `flat_face_share` of `pearlatent.descriptors`:
   the largest flat patch of the fruit surface as a share of all surface voxels (RANSAC plane
   search, 3,000 planes, tolerance 1 voxel, seed 369). Natural skin is curved; a cut leaves a
   flat face. On 22 fruit read by eye (23 October): cuts through the body 0.13 to 0.29, normal
   fruit 0.07 to 0.09, the curved 2526_O19 0.11. No cut-off separates cuts from real shapes
   (2526_G29 and I04 at 0.110 are cuts, 2526_O19 at 0.113 and 2425_J27 at 0.114 are not), so
   the number decides nothing (Ruben, 26 October 2026): every fruit at 0.10 or above was shown
   with its flat patch in red for a second look, and the eye decided. The measure does not
   separate a cut-off neck tip (0.05 to 0.08), so neck tips are found by eye on the contact
   sheet only.

Every candidate from any route is judged by eye with the codes of section 1; the screens only
propose candidates.

## 3. Blind to the grades

The decision uses the CT slices only. The contact sheet shows no grades. The first version of
the panel of section 8 (23 October) showed the grades in the fruit titles; from now on the
panel hides them by default. After the decisions, the grades of the excluded fruit are listed
next to the grades of all fruit of the same group, so a reader can see whether one grade was
removed more than the others.

## 4. The sealed fruit

At the final test the same procedure is applied to the sealed fruit (the 87 fruit of the test
boxes F, J, M and Hugo's 66 test fruit) **before any prediction for them is looked at**: the PCA
of section 2 (fitted on the 346 open 2526 fruit, not refitted) gives T² and Q, the contact sheet
shows all of them, and the same codes decide.

## 5. Reported

- the list of excluded fruit with code, group and grades;
- the number of candidates from each route;
- one sensitivity row in every main result table with all volumes kept (exclusion mode
  `all_volumes`, `pearlatent.exclusions`).

## 6. Where the decisions live

`derived/volume_decisions.csv` (ignored by git, like `exclusions.csv`), one row per judged fruit:
`fruit_id, season, decision, note`, with `decision` one of `missing_part`, `preprocessing`,
`keep`. `pearlatent.exclusions.build_exclusions` turns `missing_part` and `preprocessing` into
rows with action `exclude` and a reason starting with `faulty volume:`.

## 7. Candidates of 23 October (screen only, A = 13, 99 %)

30 candidates among the 412 shown fruit (346 open 2526 and 66 2425 validation). Claude's reading
of the panel on 23 October, **not a decision**:

| Reading | Fruit |
|---|---|
| straight cut (`missing_part`?) | 2526_L22, 2526_L26, 2526_L29, 2526_N29, 2425_C59, 2425_I44, 2425_I45 |
| preprocessing? | 2526_C03 (whole fruit darker: tissue intensity 0.65 against about 0.82 for other fruit; borderline) |
| long stalk (keep?) | 2526_K27: the fruit looked small in the grid with a speck in a corner; measured: no object above the threshold besides the fruit, but a stalk of 36 voxels (2526_A01: 12), so the body is short because the stalk counted in the 128-voxel length. This is the known stalk convention, not a failure |
| odd real shape (keep) | 2526_O19, 2425_B37, 2425_H41 |
| nothing visible (keep) | 2526_A25, 2526_D21, 2526_K12 |
| genuine large cavities (keep) | the 15 flagged 2425 suboptimal-storage fruit |

Hypothesis for the straight cuts, to ask Hugo: the fruit reached beyond the field of view of the
scanner, and the rotation that aligned the stem–calyx axis turned the straight edge of the field
into an oblique cut.

## 8. Contact sheet and descriptor screen of 23 October (Claude's first pass, not a decision)

Claude looked through all 9 pages (`derived/figures/05_contact_sheet/`, 412 fruit, no labels).
Small images, so every item below is "to look at", not a finding.

**Straight cut through the body** (the cross-section through the body centre has a flat edge,
or the long section is cut far below the neck): 2425_I44, 2425_I45, 2526_I13, 2526_I25,
2526_I28, 2526_L26, 2526_L29, 2526_N29; possibly 2526_I10, 2526_I07, 2526_L16, 2526_E04,
2526_A10, 2526_A13, 2526_H01.

**Neck tip cut off only** (flat top of the long section, cross-section round): 2425_C59,
2425_F59, 2526_D06, 2526_D10, 2526_D12, 2526_D21, 2526_D27, 2526_E28, 2526_G27, 2526_I12,
2526_L22, 2526_L28.

**Intensity** (descriptor screen): dark 2425_A36 (tissue median 0.54), 2526_C03 (0.67),
2526_I03 (0.68), 2526_L03 (0.69); brightest 2526_N15 (0.95, against a 2526 median of 0.85 and
99th percentile 0.93). Three of the four dark 2526 fruit are number 03 of their box.

**Stray object** (descriptor screen, more than 100 voxels): 2526_K13 (607), 2425_H53 (385),
2526_A30 (232), 2526_K02 (127); nothing visible on their central slices. 2526_O04 has a round
object on top of the neck that is connected to the fruit (counted as stalk).

**Pattern:** the cuts cluster in boxes I and L of 2526. If cuts depend on the box (scan
session), excluding them removes fruit unevenly over boxes; to report.

**Decided by Ruben on 23 October 2026:** a cut-off neck tip is a faulty measurement and is
excluded as `missing_part` (section 1). Confirmed on 26 October 2026, including the very minor
neck cuts; the sensitivity row with all volumes (section 5) shows whether they matter. (An
earlier proposal to keep cut neck tips was not adopted.)

## 9. Decisions of 26 October 2026 (Ruben, open fruit)

Ruben looked through the contact sheet blind first, then compared his list with section 8 and
the flat-face panel, and looked at the fruit where the routes disagreed (10 slices per fruit
for 2526_E04, H01, I19). All decisions are in `derived/volume_decisions.csv` (52 rows).

| Decision | Fruit |
|---|---|
| `missing_part`, cut through the body (20) | 2425_C59, I44, I45; 2526_A07, A10, A13, D21 (calyx end), E07, E13, G29, G30, I01, I04, I07, I10, I13, I25, I28, L07, L16 |
| `missing_part`, neck or top cut (12) | 2425_F59; 2526_D06, D10, D12, D27, E27, E28, G27, I11, I12, L22, L28 |
| `preprocessing`, deformed volume (3) | 2526_L26, L29, N29 |
| `keep` (17) | intensity only: 2425_A36, 2526_C03, I03, L03, N15; stray object not touching the fruit: 2526_K13, A30, K02, 2425_H53; real odd shape: 2526_E04, O19, O25, 2425_J27, C24; fine: 2526_I19, H01; long stalk: 2526_K27 |

35 volumes excluded: 31 of the 346 open 2526 fruit and 4 of Hugo's 66 validation fruit. Per
2526 box: I 9 (of 29), L 6, D 5, E 4, A 3, G 3, N 1, others 0. The test boxes F, J, M are not
inspected yet (section 4), so their 0 means "not looked at".

Seen on the PCA of notebook 05 (fit on the 346 open 2526 fruit, A = 13, 99 % limits; no
grades): only 6 of the 18 body cuts then on the list and 1 of the 11 neck cuts lie beyond a
T² or Q limit, so the screen of route 1 alone would have missed most cuts. The dark volumes
stand out on PC3. Position in the PCA did not enter any decision.

## 10. Decisions of 2 November 2026 (after the meeting with Hugo, 29 October)

Hugo agreed with the exclusions of section 9. Two additions, all as `preprocessing` in
`derived/volume_decisions.csv` (copy of the previous version:
`derived/volume_decisions_before_2026-11-02.csv`):

| Fruit | Reason |
|---|---|
| 2425_A36, A51, D54, A57, C43 | Dark volume: the tissue peak of the raw intensities lies at 25,000 to 35,000 and is much wider than in normal 2425 fruit (narrow peak near 57,000); tissue median 0.38 to 0.54 after min-max scaling. The cause is unknown (Hugo). D54 and C43 also look cut. |
| 2425_J46 | Stray object in the volume: a rectangular frame beside the fruit. Hugo: a stray object, omit it. |

Only 2425_A36 changes an analysis set (one of Hugo's 66 validation fruit, before: `keep`). The
other five are Hugo's encoder-training fruit, which are already out of all analysis except the
Step 0 comparison. The darker 2526 volumes C03, I03 and L03 stay in: their tissue peak is
narrow and only slightly lower (Ruben, 28 October). The stalk pieces separated from the fruit
(2526_K13, A30, K02, 2425_H53) stay in: they are the stalk, not an object.

Totals: 41 volumes excluded, of which 31 of the 346 open 2526 fruit (unchanged), 5 of Hugo's
66 validation fruit, and 5 of his training fruit.

## 11. Second check of all kept 2526 fruit, and a limit for small cuts (Ruben, 14 December 2026)

**Why.** Ten fruit were misclassified by four different models; looking at them showed clear cuts
in fruit kept in October (2526_G14, I19). So the October pass had missed cuts. To avoid removing
only misclassified fruit, Ruben and Claude looked again at **all** 315 kept fruit, on new sheets with
two long sections and four cross-sections, without grades or scores. Limit: the grades and scores
of those ten fruit had been seen before.

**Limit, the same for every fruit.** A small neck cut is no longer a reason to exclude (this
replaces "including only the tip of the neck" in section 1):

- neck: out when the cross-section at height 108 of 128 has a straight side;
- bottom: out when the cross-section at height 14 of 128 has a straight side.

Judged by eye. A measurement of the flat neck face was tried and did not separate cut necks from
normal ones. The height counts the stalk, so the limit is not exactly the same share of every fruit.

| Change | Fruit (2526) |
|---|---|
| Out (16) | C25, D25, D28, E01, E04, E23, G02, G03, G11, G14, H01, I08, I18, I19, K16, K17 |
| Back in (6) | D10, D12, D27, E28, I12 (small neck cut); E27 (no cut visible) |
| Stay, small neck cut | D03, D04, D17, D22, D24, E16, E22, G13, G17, G24, I09, I14, I22, N17 |
| Stay, other | H20 (bottom edge damaged by a large cavity); C03, I03 (dark, see section 1) |

H01 misses pieces on both sides; it was `keep` in October. E21 and H06 stay. Hugo's
answer (14 December 2026): E21 is healthy (grade corrected, `docs/methods_plsda.md` section 25), the
grades of H06 and G14 stand, and E04 and H01 seem to be rotten. Ruben: E04 and H01 stay out.

**Result: 305 open 2526 fruit (was 315).** Grades 0 / 1 / 2 / 3:

| | 0 | 1 | 2 | 3 | Median real volume |
|---|---|---|---|---|---|
| Removed (16) | 7 | 1 | 4 | 4 | 178 cm³ |
| Added (6) | 2 | 2 | 0 | 2 | |
| Now in the analysis (305), E21 as healthy | 141 | 42 | 48 | 74 | 181 cm³ |
| All excluded open fruit (41) | 12 | 8 | 6 | 15 | 175 cm³ |

The excluded fruit are not larger than the others. They are unevenly spread over the boxes: I 11,
G 7, L 6, E 5, D 4, A 3, K 2, C 1, H 1, N 1.

The sealed boxes F, J and M get the same sheets and the same limit before any prediction is looked
at. Earlier lists: `derived/volume_decisions_before_2026-12-14.csv`.


## 12. Cut check of the sealed fruit (Ruben, 18 December 2026)

Protocol of the sealed test, section 4, step 3. Same limit as section 11 (straight side at height 14 or
108 of 128), judged by eye on sheets with two long sections and cross-sections at heights 14, 35, 80
and 108, showing only the fruit code (`scripts/sealed_cut_sheets.py`; sheets and the decision list
`cut_decisions.csv` in `derived/sealed/cut_check/`, not in git). No grade or score of these fruit
had been seen; no prediction of them exists. Recorded before any feature of the sealed fruit is computed.

| Part | Fruit | Out | Kept |
|---|---|---|---|
| A: 2526 boxes F, J, M | 87 | 11: F01, F04, F07, F10, F16, F19, F25, J01 (intensity), J06, J25, M10 | **76** |
| B: Hugo's 2425 test fruit | 66 | 4: B59, C44, G18, I43 | **62** |

Box F loses 7 fruit (box I of the open fruit lost 11). Ruben first wrote B58, which is not a sealed
fruit; B59 is meant, as far as he remembers (check on `2425_page_01` if it matters). J01 is out for its
intensity, not for a cut: code `preprocessing` of section 1 (whole fruit clearly darker because a bright
voxel set the maximum of the min-max scaling), not "intensity alone". Checked the same day: median
voxel value of its body (above 0.1 after scaling) 0.43, against 0.84 for the median sealed 2526 fruit
and at least 0.80 for all others; the brightest voxel lies at height 6 of 128, at the bottom edge.


## 13. Hugo's generated pears: flagged, not excluded (Ruben, 18 December 2026)

What: the 6,000 generated pears of Hugo (`docs/methods_counterfactuals.md` section 17; run
`derived/synthetic/20261218T163708Z_check_med3d`). Many carry bright material outside the fruit: a frame
of noise along the walls of the 128³ volume, in about 24 the whole volume filled with noise.

**Measure.** Stray voxels: voxels above 0.1 (min-max scaled) outside the fruit mask (largest connected
part above 0.1, enclosed holes filled; the Med3D `fruit_mask`), counted in total per volume
(`pearlatent.synthetic_run.stray_voxels`).

**Rule.** A generated pear is labelled `noisy` when it has more than **300** stray voxels in total. No
generated pear is excluded: nothing is fitted on them (PCA and models are fitted on real pears only); they
are only projected and scored, and every result on them is shown for all pears and split by the label.

**Evidence for the threshold.**
- Reference, scans known to have a clean background: above 300 are 1 of 594 real 2425, 1 of 346 real
  2526 and 0 of 188 decoded real pears (the `decoded` volumes of run `20261216T101741Z_wedge_edits`).
  Largest value among real pears: 607.
- Blind check by Ruben: 40 generated pears, 10 drawn at random (seed 369) from each of four levels of the
  largest stray piece (≤ 100, 100 to 3,000, 3,000 to 30,000, > 30,000 voxels), shuffled (seed 2026),
  numbered 1 to 40, shown as side-view maximum projections without the count
  (`derived/figures/31_blind_check_sheet.png`, key `derived/synthetic/31_blind_check_key.parquet`).
  Ruben's call per pear (noise around the pear or not) against the rule: 38 of 40 agree for any threshold
  from 100 to 300; 36 of 40 at 607 (misses three pears with 303 to 441 stray voxels that he saw as a bit
  of noise). The two disagreements (pears 2 and 31, 365 and 58,766 stray voxels) he called odd or broken
  shapes. The threshold was chosen after seeing these 40 calls.
- An earlier level based on the largest piece instead of the total missed pear 24 (441 voxels in small
  pieces); the total is used.
- A faint-noise check (voxels above 0.02 outside the fruit grown by 2 voxels) found nothing in the
  pears called clean, and nothing in 20 random real pears: the 0.1 threshold misses no faint noise.

**Result.** 1,856 of 6,000 generated pears (31 %) are `noisy`.

**Shape is not a criterion** (Ruben): oddly shaped or deformed generated pears are kept and not labelled.

**Med3D input.** Everything outside the fruit mask is set to 0 before Med3D (rule of 2 November 2026,
`pearlatent.med3d_features`), so the frame does not reach the Med3D features unless the mask itself picks
the noise instead of the pear. The VAE encoder sees the whole volume, frame included.
