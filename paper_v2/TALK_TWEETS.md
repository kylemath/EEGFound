# Big Weights, Small Gains? — Tweet Thread Edition

*Accessible, general-audience panel-by-panel thread matching `TALK_STORYBOARD.md`. Every post is under 280 characters.*

---

## Opening Tweet (Popular-Interest Hook)

Giant AI models trained on up to 800,000 hours of human brainwaves promise to revolutionize neuroscience. We tested 6 of the biggest head-to-head against fast, classic math on a laptop. On most everyday brain tests, the giant models tie—or lose. Here is why. 🧠🧵

---

## Tweet 1 (Setup)

We pitted 6 giant EEG models (from Meta, a French-Canadian team, PulpBio, Pan's group, Lu's group, and Wu's 800,000-hour model) against classic brainwave methods across 9 tasks and 3 public datasets. Let's walk through what we found, panel by panel.

---

## Figure 1, Panel A

![Figure 1 Panel A](talk_panels/F1_A.png)

We started with two tasks none of the AI models ever saw in training: spotting rare targets and shifting attention left or right. Inside a single person's session, classic math ties or beats Meta's model in seconds. On brand-new people, Meta wins target detection (31/40 people).

---

## Figure 1, Panel B

![Figure 1 Panel B](talk_panels/F1_B.png)

Across all 7 classic brainwave tasks, timing splits the field. Meta's model leads on big, slow brain responses. On brief or passive ones (like recognizing faces or hearing odd beeps), classic methods tie or win. Even Wu's 800,000-hour model hits the exact same ceiling.

---

## Figure 1, Panel C

![Figure 1 Panel C](talk_panels/F1_C.png)

Why do people still like transfer learning here? When you only have 10 to 20 trials from a new person, Meta's and the French-Canadian model clearly win. But by 80 to 160 trials—a normal lab session—a classic geometry method crosses right past every giant AI model.

---

## Figure 1, Panel D

![Figure 1 Panel D](talk_panels/F1_D.png)

How many volunteers do you need to train on? Even with just 1 person, Meta's model starts well ahead. With 8 people, it already beats a classic method trained on 32—roughly a 4× recruitment savings. Meanwhile, Wu's 800,000-hour model tracks closely with the linear baseline.

---

## Figure 2, Panel A

![Figure 2 Panel A](talk_panels/F2_A.png)

Here is a genuine win for 3D sensor coordinates: we split our EEG cap into two alternating 15-sensor halves with zero shared electrodes. Naive transfer breaks, 3D interpolation mostly fixes it, and Meta's model beats interpolation outright without interpolating a single signal.

---

## Figure 2, Panel B

![Figure 2 Panel B](talk_panels/F2_B.png)

Move straight from one lab's amplifier to another's and every giant model drops below chance—even Meta's and the 800k-hour model! Why? Different voltage reference points flip the signal's sign. Harmonizing with whole-head averaging brings every model right back above chance.

---

## Figure 2, Panel C

![Figure 2 Panel C](talk_panels/F2_C.png)

Was Meta's model cheating off the button press? Zeroing out the signal after 350 ms made accuracy drop, but that was just sharp-edge ringing in the first layer. Fade smoothly or shift a shorter window before the press, and accuracy bounces right back.

---

## Figure 2, Panel D

![Figure 2 Panel D](talk_panels/F2_D.png)

Does fine-tuning beat freezing? On cleaned target detection, a simple frozen linear head on Meta's model actually beats fine-tuning. On brief attention shifts, fine-tuning Pan's smaller model rescues it—and sliding Meta's frozen model in 100 ms steps matches a CNN.

---

## Figure 3, Panel A

![Figure 3 Panel A](talk_panels/F3_A.png)

Looking at the actual brainwaves explains the task split. Meta's half-second chunk easily captures the big, slow target-detection wave. By contrast, brief face and passive odd-beep responses barely last 40 to 100 ms and get diluted inside long half-second or one-second chunks.

---

## Figure 3, Panel B

![Figure 3 Panel B](talk_panels/F3_B.png)

Zooming into both time and frequency during target detection reveals two signals happening together: a bright burst of very slow waves (the classic target response itself) followed by a deep, sustained drop in mid-range rhythms as the brain actively processes the event.

---

## Figure 3, Panel C

![Figure 3 Panel C](talk_panels/F3_C.png)

Checking trial-by-trial timing splits those two signals cleanly: the slow burst is tightly locked to when the image appears, while the mid-range rhythm drop is a rolling change in power. That pairing explains our biggest measurement surprise next.

---

## Figure 3, Panel D

![Figure 3 Panel D](talk_panels/F3_D.png)

Here is the reliability vs. purity trade-off: giant cross-person models (Meta, French-Canadian, PulpBio, and Wu's 800k-hour model) have great reliability and statistical power, but mix in other signals. A simple classic cross-person method tracks the pure target wave much better.

---

## Figure 4, Panel A

![Figure 4 Panel A](talk_panels/F4_A.png)

Eye blinks create huge voltage spikes on the forehead. Mathematically subtracting the eye-sensor signals cuts that forehead blink leakage by 84% while leaving the real target-detection bullseye near the back-center of the head completely intact.

---

## Figure 4, Panel B

![Figure 4 Panel B](talk_panels/F4_B.png)

After removing eye movements, target-detection accuracy holds steady or improves—proving it is genuine brain signal. On left-vs.-right attention, however, every single pipeline drops because tiny horizontal eye shifts alone carry real predictive signal.

---

## Figure 4, Panel C

![Figure 4 Panel C](talk_panels/F4_C.png)

On the famous 103-person imagined-movement dataset, raw slow waves aren't strongest over motor cortex—they are giant eye-movement patches at the temples! Forehead eye sensors alone score 89–93%. A classic spatial sharpening filter strips away eye spill and reveals motor cortex.

---

## Figure 4, Panel D

![Figure 4 Panel D](talk_panels/F4_D.png)

Switch to that eye-free sharpened motor strip and the classic geometry method barely flinches. Every giant broadband model drops: PulpBio falls near chance, and Wu's 800k-hour model (which even overlapped this dataset in pretraining) tumbles sharply too.

---

## Figure 5, Panel A

![Figure 5 Panel A](talk_panels/F5_A.png)

Inside Layer 0, pretraining literally bakes in classic signal filters. Meta and the French-Canadian model turn down slow drifts, while the French-Canadian and Pan models imprint 50/60 Hz wall-outlet hum. PulpBio boosts slow waves, neatly explaining why it fell apart without them.

---

## Figure 5, Panel B

![Figure 5 Panel B](talk_panels/F5_B.png)

Our favorite reality check: pretrained (filled) vs. completely random weights (tinted) vs. phase-scrambled (open) on target detection. The French-Canadian and Wu's 800k-hour models are virtual twins—and random weights hit 77%, just 2.4 points below 800,000 hours of training!

---

## Figure 5, Panel C

![Figure 5 Panel C](talk_panels/F5_C.png)

Layer by layer, Meta's and the French-Canadian model climb steadily. Pan's smaller model peaks early then dips in its top layers because of its reconstruction training goal (fine-tuning lifts it back up). Wu's 22-layer model peaks around layer 15, then eases slightly.

---

## Figure 5, Panel D

![Figure 5 Panel D](talk_panels/F5_D.png)

Can you skip cleaning and linearly erase eye blinks afterward? On small averaged summaries, yes. Inside the huge full-resolution streams of Meta's and the French-Canadian model, a fresh probe still recovers blink signal on new people. Clean eyes before the model sees them.

---

## Figure 6, Panel A

![Figure 6 Panel A](talk_panels/F6_A.png)

Comparing internal maps of the task shows something wild: Wu's 800,000-hour model and the French-Canadian model hit 0.825 similarity! Two separate 1-second-chunk transformers trained on >13× different data hours converge onto nearly the exact same geometry.

---

## Figure 6, Panel B

![Figure 6 Panel B](talk_panels/F6_B.png)

Turning off one sensor at a time reveals where decisions come from. Classic methods rely cleanly on the back-center target zone. Uncleaned Meta leans hard on a forehead blink sensor. Subtracting eye movements cuts that forehead reliance and restores genuine brain sensors.

---

## Figure 6, Panel C

![Figure 6 Panel C](talk_panels/F6_C.png)

Across Meta's 12 layers, target detection and fast-vs.-slow reaction-time decoding both climb with depth, while predicting the simple voltage of that single back-center sensor fades slightly. Deeper layers trade single-sensor simplicity for whole-head patterns.

---

## Figure 6, Panel D

![Figure 6 Panel D](talk_panels/F6_D.png)

Swapping internal signals between matched trials reveals two separate highways inside Meta's model: the true cognitive target signal rides through individual processing blocks, while eye blinks surge through cross-channel attention near the end at layer 11.

---

## Figure 7, Panel A

![Figure 7 Panel A](talk_panels/F7_A.png)

Projecting Meta's target-detection axis back into real brainwave units across 40 unseen people shows it isn't one textbook wave. It blends the classic slow positive wave at the back-center of the head with a long, sustained drop in mid-range rhythms right after it.

---

## Figure 7, Panel B

![Figure 7 Panel B](talk_panels/F7_B.png)

Using an unsupervised sparse dictionary—without ever peeking at task labels—pulls out a single internal feature dedicated to eye blinks. Projecting it back onto the head gives a textbook forehead blink spike right after the decision moment.

---

## Figure 7, Panel C

![Figure 7 Panel C](talk_panels/F7_C.png)

The same unsupervised tool pulls out a second crisp feature for resting visual rhythms at the back of the head. Because phases vary across people, they cancel out in a simple voltage average but light up cleanly in frequency and space.

---

## Figure 7, Panel D

![Figure 7 Panel D](talk_panels/F7_D.png)

Checking every person one by one proves this isn't an averaging artifact: 34 of 40 unseen participants (85%) sit together in the dual-blending corner, combining both the slow target wave and the mid-range rhythm drop inside the exact same model decision.

---

## Figure 7, Panel E

![Figure 7 Panel E](talk_panels/F7_E.png)

That explains the whole puzzle: a person's accuracy tracks their full time-and-frequency match to the group far better than their static head map. Giant models act as powerful broadband brain-state detectors, not pure drop-ins for one textbook wave.

---

## Figure 8, Panel A

![Figure 8 Panel A](talk_panels/F8_A.png)

Standard AI saliency maps (backward gradients) will mislead you on EEG. Causal band-stop tests prove slow waves drive target detection, and forward projections nail it. Raw gradients almost ignore slow waves (3%) and light up fast noise because of EEG's steep 1/f spectrum.

---

## Figure 8, Panel B

![Figure 8 Panel B](talk_panels/F8_B.png)

Meta's, the French-Canadian, and Wu's 800k-hour model all hit the same ~38–39% ceiling of variance explained by classic voltage + power features, leaving ~61% nonlinear leftover—yet removing just the single shared target wave collapses decoding straight to chance.

---

## Figure 8, Panel C

![Figure 8 Panel C](talk_panels/F8_C.png)

When real brainwaves shift across Meta's fixed half-second chunk seam, the default two-chunk model falls off a cliff. The fix needs zero retraining: simply running the frozen model in overlapping 50 ms sliding steps rescues accuracy right across the seam.

---

## Figure 8, Panel D

![Figure 8 Panel D](talk_panels/F8_D.png)

That same zero-retraining sliding-step trick restores honest timing explanations. Default half-second chunks stay stuck near the seam no matter when the brainwave happens; overlapping 50 ms steps track the true shift smoothly down to the millisecond.

---

## Figure 10 (Closing Summary)

![Figure 10 Operational Decision Flowchart](talk_panels/F10_full.png)

Bottom line: it's a division of labor. Use fast classic methods for full sessions, brief passive waves, or pure single-wave measures. Use Meta's frozen model for tiny data, cross-person power, or disjoint caps. Always clean eyes, match references, and check forward maps.

---

## Closing Tweet (Link to Repo)

Want the full paper, open code, all 6 model benchmarks, and every single plot? Dive into the full reproducible audit on GitHub: https://github.com/kylemath/EEGFound — feedback and new lab datasets welcome! 🙌
