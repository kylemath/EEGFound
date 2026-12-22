# Big Weights, Small Gains? Where Giant Brainwave Models Actually Beat Classic Methods

*An academic talk walkthrough written for a curious, science-savvy audience. Every panel image is followed by the spoken story for that slide.*

---

## Opening

Over the past few years, massive artificial intelligence models trained on huge amounts of unlabeled data have transformed language, vision, and biology. Naturally, neuroscientists wondered what would happen if we tried the exact same recipe on human brainwaves. Today, several research groups have released giant open-weight brainwave models trained on tens to hundreds of thousands of hours of electroencephalography, or EEG. In this talk, we test six of the biggest ones: Meta's model, the French-Canadian model from El Ouahidi and colleagues, PulpBio's model from Luca Benini's group, the smaller criss-cross model from Gang Pan's group, the large brain model from Bao-Liang Lu's group, and the brand-new model from Jibin Wu's group trained on roughly 800,000 hours of recordings.

The question we wanted to answer is practical and straightforward. Do these giant pretrained models actually beat decades of fast, classic brainwave analysis methods that run in seconds on a laptop? To answer that fairly—without getting fooled by data leaks, sloppy preprocessing, or eye blinks—we walked through four steps. First, we put the six giant models head to head against classic methods across nine everyday brain tasks, different lab hardware, and different amounts of training data. Second, we looked directly at the human brainwaves to check whether the models are reliable, whether they measure what neuroscientists actually care about, and whether they are secretly peeking at eye movements. Third, we opened the hood across all six models to see what pretraining really changed inside their weights. Finally, we went deep inside the strongest performer, Meta's model, to trace its internal circuits, its blind spots, and a simple trick that fixes its timing problem without any retraining.

---

## Stage 1A: Giant Models Versus Classic Methods (Figure 1)

### Figure 1, Panel A

![Figure 1 Panel A](talk_panels/F1_A.png)

Let's start with the cleanest possible test: two classic cognitive brain tasks from a forty-person public dataset that none of the six giant models ever saw during training. The first asks people to spot a rare target image in a stream of boring ones, which creates a big slow brainwave called the P3. The second asks people to shift their attention to the left or right side of a screen, which creates a tiny brief signal called the N2pc. Each gray line connects the same person's accuracy under a classic laptop method versus Meta's model.

Look at the left pair of columns first, where we train and test inside a single person's own recording session. On both tasks, the classic geometry-based method runs in seconds on a regular computer and matches or beats Meta's model. Now look at the right pair of columns, where we train on one group of people and predict on brand-new people the model has never met. On the big slow target-detection wave, Meta's model pulls ahead clearly, winning in thirty-one out of forty people. That gives us our first simple rule of thumb: pretraining helps you generalize across brand-new people on big slow brain responses, not inside a single person's own session.

---

### Figure 1, Panel B

![Figure 1 Panel B](talk_panels/F1_B.png)

Does that cross-person advantage hold across all seven classic tasks in the dataset? Here we stack all seven from hardest to easiest, comparing classic methods against Meta's model, the French-Canadian model, and Wu's group's new 800,000-hour model. What jumps out is a clean split by how long the brainwave lasts. On big, slow, or movement-related brain responses, Meta's model sits at or near the top. On brief, sharp, or passive background responses—like recognizing a face, shifting spatial attention, or passively noticing an odd beep—classic methods match or beat every giant model. Most surprisingly, jumping to 800,000 hours of training in Wu's group's model does not break this ceiling. On the target-detection task it ties the French-Canadian model, and on the brief passive and attention tasks it trails the classic baselines.

---

### Figure 1, Panel C

![Figure 1 Panel C](talk_panels/F1_C.png)

If classic methods are so good inside a single person's session, why do people talk so much about transfer learning with giant models? Panel C shows the crossover. When you only have ten or twenty examples from a brand-new person, classic methods do not have enough data to build a stable picture of that person's brain, so Meta's model and the French-Canadian model clearly win. But as soon as you collect a normal lab session of eighty to one hundred and sixty examples, the classic geometry-based method climbs steadily and crosses right past every giant model. Giant models shine when you have almost no data from a new person, not during a full session.

---

### Figure 1, Panel D

![Figure 1 Panel D](talk_panels/F1_D.png)

Panel D asks the flip-side question: how many different training people do you need before a decoder works well on a stranger? Even when trained on just a single person, Meta's model starts well ahead of the classic methods. By the time it sees eight people, it already beats a classic method trained on thirty-two people—roughly a fourfold savings in how many volunteers you need to recruit. Meanwhile, Wu's group's 800,000-hour model tracks closely with the French-Canadian model and a simple linear-and-power baseline, reinforcing that how a model slices up time and what kind of data it sees matters more than raw training hours alone.

---

## Stage 1B: Hardware, Cap Layouts, Timing, and Fine-Tuning (Figure 2)

### Figure 2, Panel A

![Figure 2 Panel A](talk_panels/F2_A.png)

One of the best promises of modern brainwave models is that they know the three-dimensional position of every sensor on the head. In theory, that means you could train on one cap layout and test on a completely different cap layout. To test this strictly, we split our thirty-sensor cap into two alternating fifteen-sensor caps that share zero electrodes. A naive classic method falls apart because the sensors do not match up. Standard three-dimensional interpolation repairs most of that drop, yet Meta's model—without interpolating a single signal—still edges past it, and Wu's group's model transfers cleanly too. This is a real, reproducible win for knowing where sensors sit on the head.

---

### Figure 2, Panel B

![Figure 2 Panel B](talk_panels/F2_B.png)

What happens when you take a model trained on one lab's brainwave amplifier and drop it straight onto a completely different hospital's amplifier and task? On the far left, under every model's default setup, accuracy collapses below chance—even for Meta's model and the 800,000-hour model. The culprit is simple physics: the two amplifiers measure voltage against different reference points on the head, which flips the sign of the signals. Once we re-reference both datasets to the average across the whole head, every model jumps right back above chance, and PulpBio's model leads on the shortest flashes. Giant models do not magically erase basic hardware physics, so matching reference schemes across labs is essential.

---

### Figure 2, Panel C

![Figure 2 Panel C](talk_panels/F2_C.png)

A fair skeptic should ask whether Meta's model is only winning the target-detection task because it is secretly cheating off the button press at the end of the trial. When we naively chopped off the brainwave and replaced everything after three hundred and fifty milliseconds with flat zeros, accuracy plummeted, which at first looked like cheating. It wasn't. Creating a sharp vertical cliff of zeros confuses the model's first filtering layer and introduces artificial ringing. When we fade the signal smoothly to zero or simply slide a shorter window before the button press, accuracy comes right back. Even better, when we pair target and non-target trials that have the exact same reaction time, Meta's model still wins.

---

### Figure 2, Panel D

![Figure 2 Panel D](talk_panels/F2_D.png)

Next, we asked whether gently fine-tuning the giant models beats simply keeping them frozen with a fast linear classifier on top. On cleaned target-detection data, the simple frozen linear classifier on Meta's model actually beats fine-tuning. On the brief attention-shift task, however, fine-tuning Pan's group's smaller model wakes up its top layers and brings it right up to classic methods, while simply sliding frozen Meta's model forward in small overlapping steps matches a custom neural network with zero retraining.

---

## Stage 2A: The Brainwaves Themselves and Measurement Quality (Figure 3)

### Figure 3, Panel A

![Figure 3 Panel A](talk_panels/F3_A.png)

To understand why giant models win on some tasks and struggle on others, it helps to actually look at the average brainwaves from all forty people. Here we draw a vertical dashed line at half a second, which is where Meta's model slices a one-second recording into two chunks. The target-detection wave at the top is huge and slow, easily filling the whole chunk. The face-recognition wave in the middle is a razor-sharp dip lasting barely forty milliseconds. The passive odd-beep response at the bottom is also tiny and brief, and the next beep arrives shortly after half a second. When a giant model bundles a whole second into one or two giant blocks, those tiny brief brainwaves simply get diluted.

---

### Figure 3, Panel B

![Figure 3 Panel B](talk_panels/F3_B.png)

Looking at the target-detection task across both time and frequency at the back-center of the head reveals two very different signals happening together. There is a bright red burst of very slow waves peaking around three to five hundred milliseconds, which is the classic target-detection wave itself. Right alongside and after it, there is a deep blue drop in mid-range brain rhythms—the classic quiet-down that happens whenever your brain actively processes an important event.

---

### Figure 3, Panel C

![Figure 3 Panel C](talk_panels/F3_C.png)

Panel C checks whether those two features happen at the exact same moment on every single trial. The slow red burst at the bottom is tightly locked to the moment the image appears. The mid-range blue drop above it is completely absent here, meaning it is a rolling change in rhythm strength rather than a time-locked spike. Remember this pairing, because it explains our most surprising discovery about what these AI models actually measure.

---

### Figure 3, Panel D

![Figure 3 Panel D](talk_panels/F3_D.png)

For cognitive neuroscientists, this is the most important chart in the talk. Along the bottom is reliability: how consistently a method ranks the forty people if you split the experiment in half. Along the side is specificity: how tightly a method's score actually tracks the classic target-detection brainwave at the top-back of the head once you remove blinks, background rhythms, and noise.

Notice the stark trade-off. All the giant cross-person models—Meta's model, the French-Canadian model, PulpBio's model, and Wu's group's 800,000-hour model—sit way over on the right with impressive reliability and strong group statistical power, yet they sit fairly low on specificity, meaning they are mixing in lots of other information besides that classic brainwave. By contrast, a simple classic linear method trained across people stays much closer to the actual classic brainwave. Meanwhile, every single method trained inside one person at a time collapses to near zero specificity, because fitting a custom rule for each individual washes out the real differences between people.

---

## Stage 2B: Eye-Movement Shortcuts and Spatial Filtering (Figure 4)

### Figure 4, Panel A

![Figure 4 Panel A](talk_panels/F4_A.png)

Any time you analyze human brainwaves, eye blinks are public enemy number one because they create huge electrical spikes near the forehead. On the left, you can see that bright forehead glow from blinks before cleaning. On the right, after we mathematically subtract out the eye-sensor signals, that forehead blink glow drops by eighty-four percent while the true target-detection bullseye near the back-center of the head stays completely untouched.

---

### Figure 4, Panel B

![Figure 4 Panel B](talk_panels/F4_B.png)

When we feed those cleaned recordings into our decoders, two very different stories emerge. On target detection, accuracy holds steady or even rises slightly—for instance, both Meta's model and the 800,000-hour model stay rock solid, proving they are reading genuine brain activity. On the left-versus-right attention task, however, every single method drops once horizontal eye movements are removed, because tiny eye shifts toward the target carry almost enough signal on their own to fool a decoder. Cleaning eye movements upfront is mandatory.

---

### Figure 4, Panel C

![Figure 4 Panel C](talk_panels/F4_C.png)

We see an even more dramatic version of the same trap on the famous public motor-imagery dataset, where over a hundred people simply imagined squeezing their left or right fist. On the left head map of raw slow waves, the biggest difference is not over the movement centers of the brain at all—it is a giant pair of opposite-sign eye-movement patches right at the temples. Just listening to the forehead eye channels alone solves the raw task with over ninety percent accuracy. On the right, applying a classic local sharpening filter strips away those far-field eye signals and reveals the genuine movement rhythms right over motor cortex.

---

### Figure 4, Panel D

![Figure 4 Panel D](talk_panels/F4_D.png)

When we compare raw recordings against that eye-free sharpened motor strip on twenty unseen people, the classic frequency-based geometry method barely flinches. Every giant broadband model drops noticeably. PulpBio's model falls almost all the way down to a coin flip, and even unfreezing its entire input front end only recovers a fraction of the gap. Wu's group's 800,000-hour model—which also happened to include this public motor dataset during its pretraining—likewise tumbles sharply once far-field eye signals are sharpened away.

---

## Stage 3: Opening the Hood Across All Six Giant Models (Figure 5)

### Figure 5, Panel A

![Figure 5 Panel A](talk_panels/F5_A.png)

In Stage 3, we looked directly inside the first layers of all six giant models to see what pretraining actually learned. It turns out pretraining literally bakes classic signal-processing filters right into the entry layer. Meta's model and the French-Canadian model learn to turn down slow drifts and low frequencies, and both the French-Canadian model and Pan's group's model even carve out sharp notches or spikes right at fifty and sixty cycles per second—the exact hum of European and North American wall outlets in their training data. Wu's group's 800,000-hour model similarly puts almost none of its entry-layer energy into slow waves and over two-thirds into fast frequencies. PulpBio's model goes the opposite direction and boosts slow waves, which neatly explains why it fell apart when our sharpening filter removed them.

---

### Figure 5, Panel B

![Figure 5 Panel B](talk_panels/F5_B.png)

This is our favorite reality-check plot. For all six giant models on the target-detection task, we compare three bars stacked vertically: the pretrained model on real brainwaves (filled dot), the exact same model with completely random untrained weights (tinted dot), and the pretrained model on shuffled-phase brainwaves that destroy the timing of the response while keeping the rhythm strengths intact (open dot).

The French-Canadian model and Wu's group's 800,000-hour model look almost like identical twins. Both reach nearly eighty percent accuracy pretrained, yet their completely random untrained versions already reach seventy-seven percent! That means 800,000 hours of pretraining adds only a tiny bump over random wiring on target detection—and on four of our seven tasks, random weights actually tie or beat the 800,000-hour model. Meanwhile, scrambling the timing of the brainwave still leaves one-second-chunk models well above chance because they can lean on overall rhythm power. And the two smaller models from Pan's group and Lu's group actually score slightly below their own random versions when frozen.

---

### Figure 5, Panel C

![Figure 5 Panel C](talk_panels/F5_C.png)

Checking every layer from bottom to top explains why those smaller frozen models lagged behind their own random weights. Meta's model and the French-Canadian model build up a cleaner target signal as you move deeper through the network. Pan's group's model peaks early and then dips sharply in its final layers because its training goal forces the top layers back toward raw waveform reconstruction; fine-tuning immediately lifts it back up. Wu's group's twenty-two-layer model climbs steadily to a plateau about two-thirds of the way up and eases down slightly at the very top.

---

### Figure 5, Panel D

![Figure 5 Panel D](talk_panels/F5_D.png)

Many researchers hope you can skip messy data cleaning, feed raw brainwaves into a giant model, and simply erase eye blinks with a quick mathematical projection at the end. We tested two standard linear erasure methods across all forty people. On small, averaged-down summaries they work nicely, but inside the giant full-resolution internal representations of Meta's model and the French-Canadian model, a fresh probe on brand-new people still finds plenty of leftover blink signal. Because blinks get tangled up nonlinearly across thousands of dimensions, you really have to clean them before the brainwaves enter the model.

---

## Stage 4A: Inside Meta's Model — Geometry and Circuits (Figure 6)

### Figure 6, Panel A

![Figure 6 Panel A](talk_panels/F6_A.png)

Now we zoom all the way into the strongest performer, Meta's model, and measure how similar each model's internal map of the task is to every other model's map. The single biggest similarity in the whole study is between Wu's group's 800,000-hour model and the French-Canadian model: two independently built one-second-chunk transformers trained on wildly different amounts of data end up organizing brainwaves almost identically. Meta's model aligns pretty closely with the French-Canadian model too, while looking completely different from the classic narrowband method.

---

### Figure 6, Panel B

![Figure 6 Panel B](talk_panels/F6_B.png)

To see which sensors actually drive decisions, we turned off one scalp sensor at a time and watched how much accuracy dropped. The classic method relies on a tidy spot right over the target-detection region at the back-center of the head. Uncleaned Meta's model relies heavily on a forehead blink sensor right above the eye alongside the back-center of the head. Once we subtract out eye movements first, that forehead reliance drops sharply and the model focuses cleanly on genuine brain sensors.

---

### Figure 6, Panel C

![Figure 6 Panel C](talk_panels/F6_C.png)

As a signal travels deeper through the twelve layers of Meta's model, the network gradually shifts what it cares about. Decoding the target image and decoding whether the person responded fast or slow both improve smoothly with depth. At the same time, predicting the simple voltage of that one classic back-center electrode actually fades slightly. Deeper layers trade away single-sensor simplicity in favor of whole-head patterns.

---

### Figure 6, Panel D

![Figure 6 Panel D](talk_panels/F6_D.png)

By swapping internal activations between carefully matched pairs of trials across all forty people, we found a neat division of labor inside Meta's model. The genuine cognitive target-detection signal travels mostly through the model's individual processing blocks at each token, barely touching the cross-channel attention mechanism. By contrast, eye-blink signals surge dramatically through cross-channel attention near the very end of the network at layer eleven. In other words, the brain signal and the eye artifact literally take different highways through the transformer.

---

## Stage 4B: Seeing What a Giant Model Actually Looks At (Figure 7)

### Figure 7, Panel A

![Figure 7 Panel A](talk_panels/F7_A.png)

To translate Meta's model back into real human brainwave units, we projected its main target-detection decision direction back into time, frequency, and space across all forty unseen people. Looking across all three views makes the answer crystal clear. The model is not looking at one pure, textbook target-detection wave. Instead, it blends together that classic slow positive wave at the back-center of the head with a long, sustained drop in mid-range brain rhythms right after it.

---

### Figure 7, Panel B

![Figure 7 Panel B](talk_panels/F7_B.png)

When we apply a sparse dictionary tool to untangle the model's internal stream without ever peeking at the task labels, it cleanly pulls out a dedicated eye-blink feature. Projecting that single internal feature back onto the head reveals a textbook forehead blink spike right after the decision moment.

---

### Figure 7, Panel C

![Figure 7 Panel C](talk_panels/F7_C.png)

The very same unsupervised tool pulls out a second crisp feature dedicated to resting visual rhythms at the very back of the head. Because those waves arrive at slightly different phases across people, they cancel out in a simple voltage average on the left, yet glow brightly as a clean occipital rhythm in the middle and right views.

---

### Figure 7, Panel D

![Figure 7 Panel D](talk_panels/F7_D.png)

Checking every single person one by one confirms that this blending is not a statistical illusion of averaging forty people together. Thirty-four out of forty unseen participants (eighty-five percent) sit together in the bottom-right corner, combining both a positive target-detection wave and a drop in mid-range rhythm power inside the exact same model decision.

---

### Figure 7, Panel E

![Figure 7 Panel E](talk_panels/F7_E.png)

That explains the entire reliability-versus-specificity puzzle from earlier. A person's decoding accuracy tracks how closely their full time-and-frequency pattern matches the rest of the group, far more strongly than their simple static head map. These giant models act as powerful broadband brain-state detectors rather than drop-in replacements for a single isolated textbook brainwave.

---

## Stage 4C: How to Avoid Misleading Explanations and Fix Timing Blind Spots (Figure 8)

### Figure 8, Panel A

![Figure 8 Panel A](talk_panels/F8_A.png)

If you use standard AI explanation maps that simply trace gradients backward from the output to the raw signal, scalp brainwaves will fool you. When we actually erase one frequency band at a time to test ground-truth causality, slow waves carry almost all of the target-detection signal, and forward projection methods capture that faithfully. Raw backward gradients do the exact opposite: they almost completely ignore the slow waves that matter and light up high frequencies instead, because gradients act like noise-canceling filters against the brain's naturally steep low-frequency spectrum.

---

### Figure 8, Panel B

![Figure 8 Panel B](talk_panels/F8_B.png)

How much of these giant models' internal representations can actually be explained by classic voltage and frequency-power features? Meta's model, the French-Canadian model, and Wu's group's 800,000-hour model all hit the exact same ceiling of roughly thirty-eight to thirty-nine percent, leaving about sixty-one percent nonlinear or person-specific leftover variance. Even so, erasing just the single shared slow-wave target pattern collapses decoding straight down to chance, showing that the core separating signal lives in a very simple shared direction.

---

### Figure 8, Panel C

![Figure 8 Panel C](talk_panels/F8_C.png)

Remember how Meta's model chops every second into two fixed half-second chunks? When we gently shift real recordings forward by up to a quarter second so the target-detection peak walks across that half-second seam, the default two-chunk model falls off a cliff. The good news is that you do not need to retrain anything to fix it. Simply running the frozen model in overlapping fifty-millisecond sliding steps completely rescues accuracy right across the seam.

---

### Figure 8, Panel D

![Figure 8 Panel D](talk_panels/F8_D.png)

That same zero-retraining sliding-step trick also restores honest timing explanations. With default half-second chunks, the model's apparent timing stays stuck near the seam no matter when the real brainwave happens. With overlapping sliding steps, the model tracks the true shift of the brainwave smoothly and linearly down to the millisecond.

---

## Closing Guide for Human Brainwave Labs (Figure 10)

![Figure 10 Operational Decision Flowchart](talk_panels/F10_full.png)

So after testing six giant models and decades of classic methods side by side, the takeaway is not that one camp wins everything—it is a clear division of labor. If you are running a normal full-length session with a hundred or more trials per person, studying a brief passive brainwave, or doing an individual-differences study where you need a pure measure of one classic component, fast laptop-friendly classic methods remain the better, cleaner tool. If instead you only have a handful of calibration trials or a few training volunteers, want maximum group detection power on a big slow cognitive wave, or need to transfer straight across completely different sensor caps without interpolation, Meta's frozen model paired with a simple linear classifier earns its keep. Whichever tool you pick, four habits keep you out of trouble: clean eye movements before the model sees the data, match reference schemes across amplifiers, slide short overlapping windows when timing matters, and verify every explanation with forward projections and real signal ablations rather than raw backward gradients.
