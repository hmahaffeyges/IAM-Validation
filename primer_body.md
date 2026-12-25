# IAMCell Primer

*An overview of what IAMCell measures, how it measures it, and why it matters: a meeting place for physicists, biologists, engineers and anyone curious*

---

**Who this is for.** This guide is written so that three kinds of readers can follow it without being the other two. A **power system or electronics professional** will find the cell described as a system that runs on a supply, has losses, keeps a steady operating point and has meters that need calibrating. A **geneticist who works with DNA methylation** will find the methylome treated as a record whose upkeep has a physical price, and a section on how that differs from the statistical information theory the field already uses. A **physicist** will find familiar thermodynamics applied at a new surface, and a section on what is standard and what is new. No one needs to be all three. Read it first, before the repository: it tells you what to expect, and what each part is for. It is written to be casual where it can be and exact where it must be.

---

## 1. Start here: DNA, and the notes written on it

Every cell in your body carries the same DNA, the same 3-billion-letter instruction book. Yet a liver cell and a brain cell could hardly be more different. How does each cell know which pages of the book to use?

The answer is a second layer of information written on top of the DNA: tiny chemical tags called **methyl groups**. A methyl tag sits on a specific spot in the DNA (a spot called a **CpG**, where the letter C is followed by G) and acts like a sticky note that says *"don't read this page here."* A liver cell has its own pattern of sticky notes; a brain cell has another. The full set of these tags across the genome is called the **methylome**. There are about 28 million such spots in human DNA.

The methylome is how a cell remembers what it is. It's the cell's **identity record**.

For decades, research has asked **where** these tags are: which spots are tagged in which cells, and which spots change in disease. That work has been enormously valuable, and billions of dollars a year go into it, because everyone knows the methylome matters: in cancer, aging, pregnancy, development and almost every disease.

IAMCell asks a different question: **how and why** the record is kept, and **what it costs** to keep it.

---

## 2. The big idea: the record is a running program, not a printed page

Here's the shift at the heart of IAMCell.

The usual picture treats the methylome like ink on a page: written once, then simply *there*. In reality, the tags are constantly being lost. Heat jiggles molecules; every time a cell copies its DNA, the new copy starts without tags; enzymes knock some tags off. And the cell constantly writes them back, using energy.

So the methylome isn't a static printout. It's a **program that is always running**, kept alive by a steady supply of fuel. The fuel is **ATP**, the energy molecule every cell runs on.

### It's a lot like a computer memory chip

The memory in your computer (DRAM) works in exactly this way. Each bit is stored as a tiny electrical charge that slowly leaks away. So the chip **refreshes** every bit, reading it and writing it back about every 64 milliseconds, around the clock, or the information fades. That refresh costs power. Turn the power off, and the memory is gone.

Your cells do the same thing with the methylome:

| Computer memory chip | Your cell's methylome |
|---|---|
| Bits stored as electrical charge | Information stored as methyl tags |
| Charge leaks away | Tags are lost to heat, copying and enzymes |
| Constant refresh restores the bits | Enzymes constantly restore the tags |
| Paid for with electricity | Paid for with ATP |
| Error-correcting memory tolerates a small error rate | The cell runs at a small, steady error rate |
| Physics sets the minimum energy to erase a bit (Landauer's limit) | The same physics sets the cost of keeping each tag |

That last row is the key. There's a law of physics, discovered by Rolf Landauer at IBM, that says erasing one bit of information always costs a minimum amount of energy, set by temperature. Chip designers live by it. **IAM's Law** (the Informational Actualization Model) applies the same physics to the cell: every time the cell's record is settled, there's an energy price, paid at the cell's own temperature, and it can't be avoided.

And here is what makes this exciting: **once you know the price, you can calculate what a well-kept record must look like.** Not guess it. Calculate it.

### Two ways to buy a reliable bit: the chip and the cell

Chip designers have a rule of thumb that comes straight from thermal physics. If a switch's two states are separated by an energy barrier *E*, heat flips it by accident with a probability of about *e*<sup>−*E*/*k*T</sup>. So the barrier a switch needs depends on how many errors you can live with: *E* = *k*<sub>B</sub>*T* ln(1/*p*). A logic gate that may fail only once in a million billion operations (*p* = 10⁻¹⁵) needs a barrier of at least 34.5 thermal units, and real chips spend far more than that minimum on every switch. The chip's strategy is to **pay up front so that errors almost never happen**.

The cell made the opposite choice. Apply the very same rule to a methyl tag. The error rate IAM's Law predicts, and real cells confirm, is 4.45 % per site, and it gives a barrier of ln(0.9555 / 0.0445) = **3.07 thermal units**, which is exactly the energy IAM's Law says holds each tag (Section 3). The cell's strategy is to **pay a little, accept errors, and repair them all the time**. That works because the record is built for repair: each spot has two strands (Section 2b), so a lost tag is visible and the surviving one shows how to fix it; each region carries many spots; and each tissue carries millions of cells. It is the design of error-correcting memory rather than a perfect switch.

A few numbers to hold on to. One ATP is worth 20.94 thermal units, or about 30 bits' worth of Landauer's price. Each of your cells carries about 113 million tag positions (28 million spots, two strands each, on two copies of every chromosome): about 14 megabytes of capacity, refreshed around the clock. And as with a real circuit breaker, whose switching losses sit far above the theoretical minimum, what a cell actually pays for a full erase-and-restore cycle (taking a tag off on purpose and writing it back) is 14 to 63 ATP, 420 to 1,900 times Landauer's floor.

| | A logic chip | A cell's methylome |
|---|---|---|
| Error per bit it is designed for | about 1 in 10¹⁵ or fewer | about 4.5 in 100 per spot, per strand |
| Barrier that error requires | 34.5 thermal units or more | 3.07 thermal units |
| Strategy | prevent errors | repair errors continuously |
| What makes the strategy work | very large energy margins | two strands, many spots, many cells |
| The coin it spends | electrical charge | one ATP, worth 20.94 thermal units |

The same law that sets the chip's barrier also sets the cell's **floor**: the fewest errors one ATP coin could ever buy, about 1 in a billion (Section 3). A well-kept cell runs about 55 million times above that floor. That is not waste: it is the operating point where holding the record and paying for it balance, and IAM's Law says where that point is. A cell that drifts away from it, toward fewer repairs or toward more turnover, is the thing IAMCell is built to measure.

---

## 2b. The double helix: a backup copy built into every spot

DNA is a double helix: two strands wound together, each the mirror of the other. A CpG spot has a beautiful property. Read one strand and you see C then G; read the partner strand the other way and you see C then G again. So every CpG spot is really a **pair** of spots, one on each strand, facing each other.

That means each spot can carry **none, one or two** tags:

```
   none           one             two
   C G            C* G            C* G
   G C            G C             G C*
   untagged       half-written    fully tagged
```

Here's what makes this so clever. When a cell divides, it unzips the double helix and builds a new partner for each strand. The old strand keeps its tag; the brand-new strand has none. So right after copying, every tagged spot reads **one**: half-written. That surviving tag is a signpost. It tells the maintenance enzyme exactly where to write the missing tag on the new strand, turning **one** back into **two**.

**Why three states beat two.** A computer bit is either 0 or 1, and if it flips, nothing in the bit itself tells you; computers have to add extra check bits just to notice. The CpG pair does better on its own:
- **A lost tag is visible.** Losing one tag doesn't turn "two" into "none"; it turns it into "one", a state that is itself the alarm. The cell has proteins whose job is to find exactly these half-written spots and call in the enzyme that repairs them.
- **The repair carries its own instructions.** The surviving tag marks the original strand, so the enzyme knows which side to copy from and which to fill in.
- **There's room for balance.** With three states, the record can hold a kept part and a part that is being lost and restored, and the ratio between the two becomes something the cell runs at and IAMCell can measure. A two-state record could only be all or nothing.

**Zeros are held too.** In a computer, a 0 is a definite state (an empty capacitor, a reset cell), not an absence, and resetting a bit costs energy whichever value it holds. The cell works the same way. The spots a cell keeps untagged, such as the CpG islands at the start of active genes, are held 0s, and the cell guards them closely: a stray tag turns up at such a spot only about once in every 60 to 75 checks. IAMCell reads both sides, the held 1s and the held 0s, on every sample.

For anyone who wants the biology: the protein that finds half-written spots is called **UHRF1**, and it brings in the enzyme **DNMT1**, which writes the missing tag on the new strand.

**A prediction you can check.** Because each strand loses and regains its tag on its own, the law predicts how many pairs should be half-written at any moment at well-kept spots: **8.5 %**, calculated from the energy in ATP and body temperature alone. Labs that read both strands of DNA directly have measured **6 to 12 %**. The physics lands right in the range biology measured.

**The record's balance: from three numbers to two.** Here's one of the deepest ideas in IAM's Law, in plain terms. A record that starts with three parts (like the none, one and two of a CpG pair) is kept as just two things: **what is held** and **how much is turning over**. The balance between those two is a single number, and it runs on a fixed scale:

| Where the record is | Its balance |
|---|---|
| The floor (the least error one coin can buy: the most faithful record possible) | just above ⅓ |
| A well-kept cell (the reference point) | 0.349 |
| The full surface (every identity spot at a coin flip) | ⅔ |

At ⅔, the record splits exactly half and half: half held as the record, half as the working energy that keeps it moving. That half-and-half split is exactly one bit, the basic unit of information, and the same pattern shows up in IAM's Law far beyond the cell.

In power-grid terms, the held part is the steady **DC** power and the turnover is the **ripple** riding on top of it. A well-kept cell runs about **95.5 % steady**, with a small ripple of loss and repair. A two-state record couldn't do this: with only "on" and "off" there's no room for a balance between holding and turning over. That's part of why the double helix's three states are so smart.

It's the same trick computers use to protect important data: **mirroring**. A mirrored drive keeps two copies of everything, so if one copy is damaged, the other is used to rebuild it. The double helix has mirroring built into every single tag spot, and living cells have been running it for hundreds of millions of years.

The three states also give IAMCell one of its constants directly. If a spot can be at none, one or two (0, ½ or 1), the natural spread across those three states works out to exactly **one sixth**. The same one sixth also comes out of the law's own numbers: a settled record holds half, and a paid pump can keep at most a third (½ × ⅓ = ⅙). That sixth is the share of the difference between people that each person carries across all of their cells. Because it's the person's own, it cancels when a person is compared with themselves. That makes it possible to see a change in one organ against the same person's other cells, or against their own earlier sample, with a sharper eye than comparing against everyone else.

So the shape of DNA itself, two strands and three possible states, sets a number that IAMCell uses to read each person as an individual.

---

## 3. The equations of state: what they are, and why they matter so much

### What an equation of state is

An **equation of state** is a rule that tells you how a system must behave, given the conditions it runs under. You already know some:

- **Your car's tires.** On a hot afternoon the tire pressure goes up; on a cold morning it drops. That's the gas law: pressure follows temperature. A mechanic doesn't need to check a thousand other cars to know what your tire *should* read on a cold day; the physics says.
- **A pressure cooker.** Water boils at 100 °C at sea level, but in a sealed cooker under higher pressure it boils hotter, so food cooks faster. Up in the mountains, where the air pressure is lower, water boils cooler. The boiling point is set by the conditions, every time.
- **Water and ice.** Below 0 °C at normal pressure, water is ice. No averaging of other glasses of water needed.

In each case you put in the conditions, and the law tells you the state. That's what makes engineering possible: you can design a boiler, a tire or a jet engine before you build it, because the equations of state tell you how it will behave.

### What a derivation is

A **derivation** is a chain of reasoning that starts from known laws and works, step by step, to a result. Each step follows from the one before, and anyone can check every step, the way a math teacher checks each line of a proof.

That's very different from **fitting**, which is drawing the best line through data you already have. A fitted line describes the data it was drawn through. A derived result is fixed *before* the data is seen, so the data can test it. If the data disagrees, the derivation is wrong, and everyone can see it. That's what makes a derived number trustworthy: it took a real risk, and passed.

### Why it matters that nothing is compared

IAMCell's reference comes from just two inputs, **the energy released by one ATP** and **body temperature**. Both are physical measurements, made in chemistry and physics laboratories. Neither comes from patients, and neither depends on which people were chosen as "controls."

That matters a great deal. When a reference is built by averaging a control group, it carries everything about that group: their ages, their health, their ancestry, the lab that processed them. Change the group, and the answer changes. A reference that comes from physics can't be pulled one way or another by the choice of samples. It's the same for every person, every lab and every country. It's also why the predictions could be made first and then tested against real cells.

Three things are measured rather than derived, and IAMCell says so wherever they enter: **the layout** (which spots each cell type keeps tagged, untagged or loose, read once from purified cells in the atlas), **how much healthy people differ from each other** (which sets the width of the normal operating range around the reference point, not the point itself), and **one calibration number for each laboratory**. None of them moves the reference point.

### The equations of state of the methylome

IAMCell has equations of state for the methylome. Feed them those two numbers, the energy in one ATP and body temperature, and they tell you how the record must run:

| What the equation tells you | The number | What it means in plain words |
|---|---|---|
| **The coin**: one ATP measured against heat | 20.94 | Each ATP is worth about 21 "thermal kicks" at body temperature. That's the cell's currency. |
| **The level a kept tag must hold** | 95.55 % | A well-maintained tag spot should read about 95.6 % tagged. Predicted from physics alone. |
| **The restore rate** | 21.45 to 1 | For every tag lost, the cell puts back about 21.5. |
| **The energy holding each tag** | 3.07 thermal units (82 millivolts) | Each tag is held firmly above the background jiggle. |
| **The efficiency** | 14.6 % | About one-seventh of each ATP's energy ends up holding the tag; the rest is released as heat, the running cost of keeping the record. Measured in real cells: 14.7 %. |
| **Where regions loosen** | 1/e (0.368) | A fundamental constant of mathematics marks where a stretch of DNA starts to lose its grip on its tags. |
| **The floor** | about 1 in a billion | The least error one ATP coin can buy: the most faithful record possible. No reading falls below it. |
| **The ceiling** | a coin flip, ½ | The most a record can be filled: every identity spot at 50/50. |
| **The person's share** | one sixth | From the double helix itself, one sixth of how people differ from each other is carried by the person across all their cells. |

**Why this changes everything:** until now, nobody could say what the methylome *should* look like. "Normal" meant "whatever the comparison group looked like." Now there's a number that comes from physics, the same in every lab and every country. The prediction of 14.6 % efficiency, made before looking at the data, matched the 14.7 % measured in real cells. That's the moment a field gets a law.

---

## 3b. Where the law comes from: Landauer, Einstein, and the cell

Physics has two kinds of rules, and it helps to tell them apart.

- **Field equations** say how something responds to what is in it. Einstein's equations of general relativity are the famous example: tell them how much matter and energy sit in a region, and they tell you how space and time curve there.
- **Equations of state** describe a material's own settings and how they hang together: the gas law for the air in a tire, or how water turns to ice. Field equations need them to finish the job. Cosmologists cannot work out how the universe expands until they know the equation of state of each thing in it.

Three steps lead from there to the cell.

1. **Information has a price (Landauer, 1961).** Rolf Landauer showed that erasing one bit of information must release at least a tiny, fixed amount of heat, set only by temperature: *k*<sub>B</sub>*T* ln 2. This is established physics. In 2012 a team in Lyon trapped a single microscopic bead in a two-well "memory" and measured the heat of erasing it: it settled at exactly Landauer's limit (Bérut and colleagues, *Nature* 483, 187).
2. **Even gravity can be read as an equation of state (Jacobson, 1995).** Ted Jacobson started from the rule that links heat, temperature and entropy (δ*Q* = *T* d*S*), applied it at every tiny horizon in space, and out came Einstein's equations. His conclusion, in his own words: "the Einstein equation is an equation of state" (*Physical Review Letters* 75, 1260). Thermodynamics, applied at a surface, produces the law of gravity.
3. **IAM's Law (a candidate law of physics).** Every time a possibility becomes a settled record, the price is *k*<sub>B</sub>*T* ln 2 for each bit. It is paid on the nearest surface able to hold the record, at that surface's own temperature, and it is never refunded. The same rule is applied at the edge of the universe, at black holes, in computer chips, in quantum computers, and in the cell. In the cell the surface is the chromatin, the packaged DNA, at body temperature, and the currency is ATP.

**The same rule at three surfaces.** Jacobson's rule, heat equals temperature times the change in entropy, works because a horizon holds a fixed amount of information per patch of area: one bit for every 7.2 × 10⁻⁷⁰ square meters, a patch about three times the Planck area, the smallest area in physics. IAM's Law uses the very same rule at every surface that holds a record. At the edge of the universe it gives Friedmann's equations for how the universe expands, unchanged, with one entry added for the records being written. On the DNA, where each tag spot holds one bit, at body temperature, with one ATP as the coin, it gives the methylome's equations of state. IAM keeps the horizon's entropy rule exactly as Bekenstein and Hawking found it, and adds only the count of records written. The full side-by-side table is in the equations-of-state document.

Put these together and the cell's rules fall into place. IAM's Law plays the part of the governing law. The rules it gives for the methylome (how firmly a tag is held, how often it is lost and restored, where regions loosen, the floor and the ceiling) are the **equations of state of the chromatin surface**: the methylome's version of the gas law, worked out from ATP and temperature.

*How sure is each piece:* Landauer's price and Jacobson's result are established physics. IAM's Law is a candidate law, put forward to be tested. The methylome's equations of state are derived from it, and their predictions have been checked against real cells.

---

## 3c. Information in two senses: what methylation researchers already use, and what is different here

Methylation research already speaks the language of information. Researchers measure **methylation entropy**: how mixed the patterns of tags are across the DNA molecules read at a region, counted in bits. They measure **divergence**: how far one sample's pattern of tags sits from another's. These tools come from Claude Shannon's information theory, and they are good tools. IAMCell uses them too.

But in that use, a bit is only a count. It has no temperature, no price and no fixed zero. An entropy of 0.4 bits is high or low only compared with another sample's entropy, so the answer still depends on which samples were chosen.

IAM's Law adds the physics that Shannon's formula leaves out. Shannon's entropy and the entropy of thermodynamics are the same formula, apart from one conversion factor, *k*<sub>B</sub> ln 2, which turns bits into energy at a given temperature. Landauer showed that the factor is real: settling a bit costs *k*<sub>B</sub>*T* ln 2 of heat. Once each bit carries a price at 310 K, paid in ATP, a pattern of tags is no longer only a statistic. It is an energy budget, and an energy budget has a fixed reference point and a fixed scale.

| | Statistical information (the field's usual use) | Physical information (IAM's Law) |
|---|---|---|
| What a bit is | a unit of count | a unit of count with a price, *k*<sub>B</sub>*T* ln 2 |
| Temperature | does not enter | sets the price (310 K) |
| What a reading is compared with | other samples | the reference point the law derives |
| What a high entropy means | more mixed than the comparison | a measured distance from the reference point, toward the ceiling |
| What a change over time means | different from before | a change in how the record is run: more repair or less, at what cost |

So IAMCell does not throw away the field's statistics. It gives them a ruler. The per-cell entropy reading in IAMCell is the field's entropy, read against the level the law sets at every spot.

---

## 3d. What a physicist will recognize, and what is new

A physicist will recognize most of the parts. Landauer's bound and Bennett's account of reversible computing set the price of erasure. A two-state system with a barrier of *M* thermal units misreads with a probability of 1/(1 + *e*<sup>*M*</sup>), and that is IAMCell's floor. The way the cell spends free energy to buy accuracy belongs with Hopfield's kinetic proofreading (1974), in which an enzyme lowers its error rate by spending energy. The steady exchange of losses and restores is a nonequilibrium steady state, and "equation of state" is used in Jacobson's sense.

What is new is where these are applied and how they are used:

- **The surface and its coin.** The record is placed on the chromatin surface, at the cell's own temperature, with one ATP (20.94 thermal units) as the coin and two ATP per restore. Everything else is derived from those.
- **A law across the genome.** How firmly a region holds its tags depends on how loose the region is, and the turning point sits at 1/*e*. This gives an expected level at every one of the 28 million spots, for every cell type, from physics and the measured layout.
- **A calibrated gauge.** The derived reference point, floor and ceiling are used as a measurement scale, the way a standard is used in metrology, with one calibration number per laboratory and an uncertainty on every reading. The predictions were written down before the data they were tested on.
- **The three-to-two balance.** The record's balance runs from just above ⅓ at the floor to ⅔ at the full surface, and sits at 0.349 in a well-kept cell. The same ratio appears elsewhere in IAM's Law, which is why the book treats the cell as one surface among several.

*How sure is each piece:* the parts a physicist will recognize are established. Their application to chromatin, the expected level at every spot and the gauge are derived in IAM's Law and tested on data; the law itself is a candidate.

---

## 4. Comparing versus measuring: the thermometer

Imagine checking for a fever with no thermometer. All you can do is put your hand on someone's forehead and compare it with other foreheads. Is this one warm? Warmer than the others? It depends on whose foreheads you compared with.

That's how methylation research works today. A sample is compared with "control" samples, and the answer changes depending on which controls were chosen. There's no zero and no fixed scale.

IAMCell is the **thermometer**. IAM's Law fixes the marks on the scale from physics:

```
   floor ............... reference point (1) ............... ceiling
   the least error       a well-kept cell                    every identity spot
   one coin can buy                                          at a coin flip
        <---- less writing          |          more writing ---->
```

One sample, by itself, gets a reading: how far it sits from the reference point, and how far from the ceiling, with a stated uncertainty. No comparison group is needed. That's the difference between **comparing** and **measuring**, and it's why this is a new field: the **physical metrology of the methylome**. Metrology is the science of measurement, the same science that defines the meter, the kilogram and the second.

In IAM's reading, a cancer cell doesn't sit on the "falling apart" side. It sits to the **right** of the reference point: it writes **more**, filling its record toward the ceiling, and it keeps its identity while doing it. That picture, of cancer as a new writing surface rather than simple decay, gives researchers a direction and a distance to measure. It is a prediction of IAM's Law, and it is being tested.

---

## 4a. Reading the gauge

Every reading IAMCell gives for maintenance is a position on one scale: the cell's own maintenance error divided by the error IAM's Law says a well-kept record must run at. The reference point is 1. The two ends of the scale are fixed by the same physics, and each end means something you can picture.

| Mark on the gauge | Reading | Maintenance error per spot | Share of each ATP that holds the record | Disorder per spot | The record's balance |
|---|---|---|---|---|---|
| **The floor** | about 0.00000002 | about 1 in a billion | 100 % | essentially none | just above ⅓ |
| **The reference point** | 1 | 4.45 % | 14.6 % | about 0.26 bits | 0.349 |
| **The ceiling** | about 11 | 50 % (a coin flip) | 0 % | 1 bit, the most a spot can carry | ⅔ |

The end values shown are for a typical cell; they shift a little with how loosely held a region is.

**The left end is about efficiency.** The share of each ATP that ends up holding the record is the energy holding the tag divided by the coin. A well-kept cell runs at 14.6 %. At the floor, the whole coin would hold the record: every bit of energy spent would become fidelity and none would leave as heat. That is a limit, like a perfectly efficient engine or absolute zero: something to measure against, approached but never reached by anything that is running. A reading below 1 means a cell making fewer errors than the law's point, doing less writing.

**The right end is about a full surface.** Toward the ceiling, errors rise, more and more of each coin leaves as heat, and the disorder at each spot climbs toward one full bit. At the ceiling every identity spot reads 50/50. The surface is saturated: it carries the most writing it can carry, and the writing no longer says which cell it belongs to. Picture a library where every book has been reshelved at random: the shelves are full, and nothing can be found. In grid terms, it is a line where every watt delivered turns to heat and none reaches the load. In cosmology, the surface that is full in this sense is a black hole's horizon, which carries the most entropy any surface of its size can hold. A reading above 1 means a cell writing more than the law's point, with its disorder rising.

**What moves a reading.** The gauge does not say "good" or "bad." It says where the record is being run, and how far that is from where physics says a well-kept record runs, with an uncertainty on every reading. The normal operating range around 1 comes from how much healthy people differ, so a reading inside it is ordinary variation, and a reading beyond it is a measured departure.

---

## 4b. Why the field has had to rely on statistics, and what changes now

Methylation researchers are not using statistics because they like statistics. Four hard limits of measurement push them there.

**1. Measuring the record destroys it.** No one can put a living cell under a microscope and read its 28 million tag spots as they change. The standard chemistry, bisulfite treatment, turns untagged C letters into U so a sequencer can tell them apart, and in the process it breaks up most of the DNA: careful tests found that at least 84 to 96 % of the DNA is degraded (Grunau and colleagues, 2001). The cell also has to be broken open to get its DNA out. Each sample is one frozen snapshot, so the only way to see change over time has been to compare different cells from different people.

**2. Grinding cells together blurs a sharp picture.** On a single DNA molecule, a tag spot is either tagged or not: a 1 or a 0. Most tests grind up thousands or millions of cells together, the "soup problem." If a spot reads 50 % tagged in the soup, there is no way to tell whether every cell is half-tagged or half the cells are fully tagged and the other half are bare. A blood or tissue sample is also a mix of dozens of cell types, so the signal has to be unmixed by calculation (deconvolution).

**3. A single cell gives very little to read.** One cell has only two copies of each chromosome, so there are only two molecules to read at any spot, and some are always lost along the way ("dropout"). Single-cell methods usually read about 5 to 20 % of the spots in a cell (the newest reach about half), and the missing majority is filled in by prediction from neighboring spots (imputation).

**4. The cell itself runs on noisy hardware.** Even a perfect, harmless microscope would find that two identical liver cells side by side do not carry identical records. The enzymes that keep the tags work in a warm, jiggling environment, so individual spots flicker as tags are lost and put back. The true signal is a spread of probabilities across many cells, not one fixed blueprint. So statistics is not just a patch for imperfect instruments: it is the natural language of a record kept by noisy machinery.

Newer long-read machines (Oxford Nanopore and PacBio) read native DNA molecules directly, without the harsh chemistry, and are bringing single molecules closer into view.

### What changes once the methylome has equations of state

Each of the four limits stays a limit of the instruments. What changes is what a reading can be compared against.

| The limit | Until now | With the equations of state |
|---|---|---|
| **One frozen snapshot** | The snapshot is compared with other people's snapshots | The law fixes where a well-kept record must sit in steady state, so a single snapshot gets a distance from that point and from the ceiling, with its uncertainty. The same person can be read again later against their own earlier sample: their share of person-to-person variation (one sixth) cancels |
| **The soup** | The 50 % spot is ambiguous; the mix is unmixed against reference samples | The Deconvolver finds which cells are present. Each cell is then scored on the law at its own layout, and the maintenance reading is taken from whole molecules (a lost tag between two held ones on the same molecule), not only from averages |
| **Sparse single-cell data** | Missing spots are imputed from patterns in other data | Every spot has an expected level from physics, set by its neighborhood: how loosely held the surrounding region is, meaning what share of its nearby spots the cell does not maintain. Missing spots are not invented, and a reading needs only enough molecules to state its uncertainty |
| **Noisy hardware** | The spread is described after the fact, from samples | The spread is predicted. The flicker is the steady exchange of losses and paid restores: about 21.5 restores per loss, a maintenance error rate of 4.45 % per site, 3.07 thermal units holding each tag. Its center and its width follow from ATP and body temperature |

The fourth row is the deepest. The field has found, correctly, that the methylome is a probability distribution. IAM's Law says *which* distribution: the one that comes from paying *k*<sub>B</sub>*T* ln 2 at 310 K with the coin of one ATP. The statistics turn out to be the physics. Noise has a temperature, and the temperature sets the scale.

*How sure is each piece:* the four limits are established measurement science. The predicted spread, maintenance error rate and restore ratio are derived. Reading long-read data through IAMCell has not yet been tested.

---

## 5. Running a cell is like running a power grid

A power grid and a cell solve the same problem: keep a system running steadily, all the time, with a continuous supply, while losses happen everywhere and have to be made up as they occur. The match is close enough that the cell's numbers can be written in volts (each energy converted the way batteries and cell membranes are):

| Power grid | In volts | Your cell |
|---|---|---|
| Background electrical noise | 26.7 mV | The thermal jiggle at body temperature |
| The supply voltage | 0.56 V | One ATP |
| One full operation | 1.12 V | One tag restored (it costs two ATP) |
| How far the signal sits above the noise | 82 mV | How firmly each tag is held |
| Line losses as heat | 85 % | The share of each ATP released as heat |

And the grid's tools match the cell's readings:

| A grid operator... | IAMCell... |
|---|---|
| calibrates every meter against a standard, with one correction factor per meter | gives each laboratory one calibration number, measured once |
| runs a *state estimator* to work out where power is flowing from many meters | works out which cells a blood sample's DNA came from |
| watches the angle between voltage and current (the *power factor*) | measures the angle between a cell's state and the state the law predicts |
| raises an alarm when a reading strays beyond its noise | flags a cell whose maintenance strays beyond its uncertainty |
| draws trouble on a map so a cluster shows as a patch | draws the genome on an equal-area map so a cluster of changes shows as a patch |
| compares one feeder with the other feeders on the same bus | compares one organ's cells with the same person's other cells |

### The cooling plant

A large data center draws tens of megawatts, and on average about a third of its power goes to cooling and other overhead (the industry's power usage effectiveness sits near 1.5). Your whole body, keeping every cell's record along with everything else it does, runs on about 100 watts: the food energy of roughly twenty bananas a day. It has no separate cooling plant. The 85 % of each ATP that leaves the record as heat is not simply lost: it is part of the heat that holds you at 37 °C, and that temperature is what sets the scale of IAMCell's gauge. In the cell, the heat of keeping the record helps keep the conditions the record needs.

---

## 6. What IAMCell is made of: four parts

IAMCell is released as four parts, each with its own permanent public record (a DOI) so anyone can cite it, download it and check it.

**1. The atlases: the maps.** A reference of what each of 74 cell types looks like, at all 28 million tag spots: 58 cell types in the base atlas and 16 more added so that the Deconvolver can recognize them. It is built from 170 sequenced libraries of purified cells, almost all from a landmark atlas by Loyfer and colleagues (Nature, 2023), and we gratefully build on their open data. Ours adds what no atlas has had before: at every spot, **the level IAM's Law says it should read**, plus noise maps, each cell type's "birth marks" (the spots that identify it best) and much more. There's a sequencing atlas (Atlas_IAMCell v3, published) and an atlas for the widely used methylation arrays (IAM-Atlas v2.1, published).

**2. The reference scale: the ruler.** The physics itself, as a small program anyone can run in their own work: the equations of state, the floor, the reference point and the ceiling, all computed from ATP and temperature.

**3. The Deconvolution Suite: the sorter.** A blood sample holds DNA shed by cells from all over the body. The Deconvolver works out which cell types the DNA came from, and how much from each, with an honest margin of error on every share. It runs on both sequencing and array data.

**4. The Fidelity Suite: the instrument.** The complete machine. One sample goes in; out comes a reading for the whole sample and for every cell type found in it: how well its record is being kept, how far from the reference point, and how sure we are.

---

## 7. Where the pieces come from

Good science stands on others' shoulders, and we credit them gladly. IAMCell joins three traditions:

**From DNA methylation research:** the atlas measurements (Loyfer et al.), the chemistry for reading tags (bisulfite sequencing and arrays), the standard quality checks, and the basic idea of sorting a mixed sample against reference cell types.

**From cosmology, the study of the universe's oldest light:** this surprises people, but it fits beautifully. Cosmologists who map the faint glow left over from the Big Bang (the cosmic microwave background) had to solve the same problem we have: pull a tiny, precise signal out of a huge, noisy sky. Their tools, brought into methylation research for the first time, include:
- **HEALPix**, a way of dividing a sphere into equal-area pixels, used here to lay out the whole genome as one map;
- **split-half noise maps**, which tell the measurement's own noise apart from real differences between people;
- **foreground masks and templates**, which set aside spots that would mislead (like the sex chromosomes);
- **stacking**, which adds up many faint signals into one clear one;
- **end-to-end simulations**, which test the whole pipeline on data where the right answer is known.

**From electrical engineering and measurement science:** the power-system logic (supply, losses, ratings, alarms) and the rules of metrology: every result carries its uncertainty, and every number traces back to the fundamental constants of physics.

**What's ours:** IAM's Law and its equations of state; the fixed scale with its floor, reference point and ceiling; the law's level at every spot in the atlas; reading one sample without controls; scoring each cell type found in blood on the law; the person's sixth from the double helix; and the single calibration number per laboratory.

---

## 8. Why it's different, side by side

| The task | How it's done today | How IAMCell does it |
|---|---|---|
| What a sample is compared against | Control samples chosen for each study | A scale computed from physics, the same everywhere |
| Reading one person's sample | Needs a comparison group | One sample, measured on its own |
| Making labs agree | A correction for each site, often hundreds of thousands of them, refit for every study | One number per lab, measured once (the reference lab needs none at all) |
| Which cells a blood sample came from | Shares, often without a margin of error | Shares with an honest margin of error on every one |
| Whether an organ's DNA in blood has changed | Compared with control blood | Each cell type measured on the law, no control blood |
| Change in one person over time | Compared with population averages | Measured against the person themselves, with a narrower margin |

---

## 9. What becomes possible

This is the part that's hard to overstate. When a field moves from comparing to measuring, everything built on it can change. Thermometers transformed medicine; standard units transformed engineering. A true measurement scale for the methylome opens doors like these:

**Understanding how and why, not just where.** For the first time, a change in the methylome can be read as a change in how the record is being *run*: more writing or less, a loss of efficiency, a shift in cost. That turns a static map into a living, measurable process.

**Finding cancer earlier, from blood.** Cells all over the body shed DNA into the bloodstream. IAMCell is being built to sort that DNA by cell type and measure each one on the same scale, so a change in a single organ could show up in a blood draw, long before symptoms.

**Better, faster drug trials.** Today, judging whether a drug works often means waiting for outcomes in large groups. With a measurement scale, each patient becomes their own reference: does the treatment move a cell type's reading back toward the reference point, and by how much, with what certainty? That could make trials smaller, faster and more precise, and show which patients are responding early.

**Following treatment, step by step.** Because each reading is a measurement rather than a comparison, a person's readings can be followed over time on the same scale, to see whether a therapy is working and whether a cancer is returning.

**Care at every stage of life.** A clear picture of how well a body's cells are keeping their records could help guide care through pregnancy, through aging, and through the end of life, when understanding what the body is doing matters most.

**Labs around the world, speaking one language.** With one number calibrating each lab to the same physical scale, results from hospitals and research centers everywhere could be pooled and compared directly. The field's huge investment in data could finally add up into one shared picture.

**Questions nobody has asked yet.** Every new measuring tool, from the microscope to the telescope, revealed things its builders never imagined. A methylome that can be measured in energy and bits invites questions about aging, development, the environment, and how life keeps its information intact.

---

## 9b. A small cosmos

At the largest scale, the universe's record is kept on a two-dimensional surface, its horizon, while the events it records happen in the three dimensions inside. IAM's Law says the cell keeps its record the same way. The DNA sits in a three-dimensional nucleus, but the record itself, the tags, is written on the two-dimensional surface of the double helix, and it is paid for at that surface's own temperature.

**Time is left out of the record.** IAM's derivation shows what is kept when a record is written. It starts as three parts and is kept as two: *how much* (the scale) and *the balance* (held against turning over). The third part, the phase of the ringing, is dropped, and that phase is time itself. What the record keeps is that something happened, and how much; when it happened in the cycle is discarded. In that sense the methylome is a small cosmos: a running record on a surface, with duration removed.

**The record answers to how we live.** Smoking is the everyday example. It changes tags at known spots in blood DNA; the best-known is in a gene called *AHRR*. After a person quits, most of that change drifts back over years, while a few spots stay changed for decades. That much is established biology. What IAMCell adds is a way to read *how the running of the record changed*: more writing or less, the cost per restore, and whether the change sits inside the person's own operating range. One person's record can then be followed over time as their choices change.

*How sure is each piece:* the surface record and the dropped phase come from IAM's derivation; the smoking marks are established biology.

---

## 10. Where it stands

The physics is derived, and its predictions have met real data. The atlases are published. The four parts of the software are built, and each reading is tested on samples where the right answer is known. The next step is running real data from labs around the world through the complete instrument, and inviting researchers everywhere to test it, check it and build on it.

That's how science should work: the law, the code and the data in the open, so anyone can see for themselves.

---

## 11. Before you open the repository

**How the repository is laid out.** The repository follows the four parts above, plus the documents and the instrument itself:

| Folder | What you will find |
|---|---|
| `1_atlases` | the two atlases, what each layer holds, and their DOIs |
| `2_reference_scale` | the law's equations as a small program, and the full derivation in long form |
| `3_deconvolution_suite` | the Deconvolver: which cells a sample holds, and how much of each |
| `4_fidelity_suite` | the readings: how well each cell's record is being kept |
| `5_Explanatory_Supplement` | the Instrument Handbook (one entry for every tool, with its equation, inputs, test and code), how each kind of sample is read, the glossary, and this primer |
| `IAMCell_Instrument` | the complete instrument: one command reads one sample from start to finish |

**Every number carries a label.** You will see these words throughout. **Established**: standard physics or biology, cited. **Derived**: follows from IAM's Law with nothing fitted. **Measured**: read from data, with its source and its uncertainty. **Candidate**: IAM's Law itself, put forward to be tested. **Open**: not yet settled, and said so. A reader can trust a page to tell which kind each number is.

**Where to start, by background.**
- *Power systems and electronics:* Sections 2, 5, 4 and 4a, then the equations of state in `2_reference_scale`. The grid terms beside each Handbook entry translate every tool into grid language.
- *Methylation biology:* Sections 2b, 3c, 4a and 4b, then `1_atlases` and the Handbook. The glossary pairs each IAMCell term with the field's usual name.
- *Physics:* Sections 3b and 3d, then the long-form derivation in `2_reference_scale`, which goes step by step from the price of a bit to the expected level at every spot.

**Check it yourself.** Make your own copy of the repository on GitHub (a fork), and two workflows run on GitHub's free machines with nothing to install. **Run the equations** computes every equation of IAM's Law and checks every place the instrument uses them. The **planted checks** run the instrument on samples where the right answer was planted first, and report whether it was found. Every Handbook entry links to the code that does what it describes.

---

## 12. Glossary

{{GLOSSARY}}

---|---|---|
| The tags on the DNA | DNA methylation (5-methylcytosine at CpG) | the record |
| A reference map of cell types | methylation atlas, reference methylome | Atlas_IAMCell v3, IAM-Atlas v2.1 |
| Working out which cells a sample came from | cell-type deconvolution | the Deconvolver |
| How often kept tags are lost and restored | maintenance methylation fidelity, error rate | IAM-A (maintenance error against the law) |
| How mixed the tag patterns are, cell by cell | methylation entropy | Met-A (entropy against the law-set level) |
| Changes that cluster along the DNA | clustered differential methylation (like DMRs) | C-score (clustered changes) |
| One correction for a laboratory | batch correction | the laboratory term |
| The normal range around the reference | reference interval | the operating range |
| The best a record could ever be kept | (no field equivalent) | the floor |
| A record at a coin flip everywhere | (no field equivalent) | the ceiling, the full surface |

---

*IAMCell is a research tool for scientists. Like every new method in medicine, its path to helping patients runs through peer review, independent replication and clinical studies.*
