# The cheapest real recording: options, costs and who could help

Written 16 Dec 2026 as an option for the JOSA B submission, not a plan
anyone has agreed to. The experiment itself is `recording_protocol.md`
(Tier A, two-beam). Nothing here changes the paper unless a recording is
actually made, in which case Supplement 1, Section S14 and Sec. 5 of the
manuscript take its result, whatever it is.

## What a recording would and would not buy

Both earlier decisions turned on simulation-only evidence (JOSA A 620231:
"we also currently restrict the number of considered papers that rely on
computer-simulated results"; Applied Optics 622884: "no physical recording is
presented in support of the central claim"). A Tier A recording answers that
directly, in the one design space a two-beam setup controls: does choosing the
dose and beam ratio through the calibrated model hit a target grating strength
better than choosing them through a linear dose response? It does **not** test
the headline numbers (arbitrary exposure profiles, budgets 4 and 8); the paper
must keep saying so. The pass and fail rules are already fixed in S14
(primary endpoint: the model design wins at least 7 of 8 design pairs).

It also needs one thing the literature data cannot give: a dose series in the
same film, which calibrates the model before the test exposures.

## Option 1: use a lab that already has the setup (lowest cost)

A two-beam interferometer on an isolated table, a single-mode laser, a beam
splitter, mirrors and a power meter are standard in a holography lab. Using
one costs the film and the time, not the equipment.

| Who | Why them | What we know | Not verified |
| --- | --- | --- | --- |
| Prof. Joby Joseph, Physics, IIT Delhi | Heads the Optics and Photonics Centre; his Photonics Research Laboratory lists holographic data storage, digital holography and 3D interference lithography, which use two-beam and multi-beam interference setups | From the IIT Delhi physics faculty page | Whether they take outside students, which laser wavelengths they have, whether photopolymer film is on hand |
| Prof. Shubhashish Banerjee, Ashoka | The protocol already names him as the person to ask who on campus has optics equipment | From `recording_protocol.md` | Nothing asked yet |
| Prof. Pramoda Kumar, Physics, Ashoka | Experimental soft matter; electro-optics and polarized light microscopy, so likely lasers, polarizers and optical mounts | From the Ashoka physics people page | Whether there is a laser and a vibration-isolated table |
| Prof. Susmita Saha, Physics, Ashoka | Magnonics lab with a MOKE microscope, which runs on a laser and an optical bench | Same page | Laser wavelength and coherence; table |
| Pradip Vasant Chaudhari, Junior Scientific Officer, Physics, Ashoka | Knows what equipment the department owns and where it is | Same page | Nothing asked yet |

Film is the one thing to buy in this option. The protocol asks for one
commercial self-developing photopolymer whose sensitive band matches the
laser that the lab has (Bayfol HX is the medium the paper's twin is
calibrated for). We have no current price or Indian supplier for Bayfol HX
film; Covestro supplies it, and asking the lab first tells us which
wavelength to buy for.

## Option 2: a hobby kit, if no lab is available

Litiholo sells self-developing photopolymer kits (litiholo.com, read
16 Dec 2026):

| Item | Price on the page | What the page says | What it does not say |
| --- | --- | --- | --- |
| 20-Pack Hologram Kit | $239.99 | laser module, optical mounts, 20 plates 2"x3"; "Self-developing holographic photopolymer develops as it exposes"; standard kits "ship in January" | laser wavelength, power, whether single-mode; the plate's sensitive wavelength; international or India shipping |
| Film refills | from $99.99 | | same |

Two limits before spending anything: the kit's mounts are built for its own
geometry, so the two-beam unslanted transmission layout of the protocol still
needs a beam splitter and two mirrors; and without the plate's datasheet the
model cannot be set up for it. Litiholo's support address is on its site, if
you want to ask about wavelength and shipping to India before deciding.

## Option 3: buy the measurement and optics yourself (most expensive)

Prices seen on Edmund Optics India on 16 Dec 2026, as a sense of scale:
a 532 nm 25.4 mm polarizing beam-splitter cube at Rs 1,28,130 and the EO
Deluxe power meter body at Rs 1,48,149 with the sensor sold separately. Both
are reasons to borrow rather than buy. Diffraction efficiency is a ratio of
two powers, so a photodiode with a linearity check is enough for the ratio;
the absolute intensity at the film (the paper's largest systematic) still
needs a calibrated meter, which any optics lab has.

## Cost summary

| Option | Spend we can name | Unknowns |
| --- | --- | --- |
| 1. Host lab | film only | film price and supplier; lab access and dates |
| 2. Litiholo kit | $239.99 plus shipping, plus a beam splitter and two mirrors | wavelength, coherence, shipping to India, plate datasheet |
| 3. Own optics | more than Rs 2.7 lakh for a cube and a meter body alone | laser, table, film |

## Timing against the submission

Submitting to JOSA B without a recording is possible: the paper states the
gap, and the protocol fixes the test in advance. A recording made after
submission can go into a revision if reviewers ask for it. Making it before
submission makes the paper stronger and delays it by however long lab access
and film take. That trade is yours to make.

## If you go ahead

1. Settle every **[FIX BEFORE EXPOSURE]** item in `recording_protocol.md`.
2. Commit and tag it (`git tag wp5-preregistered`), before the first exposure.
3. Record the calibration dose series first; `scripts/plan_recording.py`
   then writes the predictions for the test exposures, which are committed
   before those exposures.
