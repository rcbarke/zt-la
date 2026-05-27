---

## 9. Aperture Science Inter-Lab Ad Break

> Two readers volunteered to record the closing remarks. We have left their tape unedited.

### 9.1 Cave Johnson on adversarial CSI

> *[GLaDOS PA system static. Cave Johnson's voice, mid-rant.]*
>
> Alright, I've been thinking. When the channel gives you CSI, **don't trust it.** Trust is what they want. They want you to take that nice quantized 4-bit CQI report, plug it straight into OLLA, and let life — *life* — pick your MCS for you.
>
> Well, screw that. Demand to see the *ground truth.* Demand to see the manager! Make life rue the day it thought it could give Cave Johnson an over-reported CQI. Do you know who I am? I'm the man who's gonna burn your link adaptation down. With the lemons. With the *combustible* lemons. I'm gonna get my engineers to invent a combustible CQI report that detonates the moment the gNB scheduler tries to consume it. Caroline! Caroline, do we have engineers in Holcombe? We have engineers in Holcombe. Get me Ryan and Tolunay. Get me Alireza. Get me Boccuzzi on the line. He understands radio resources. *Useful man. Reasonable man.* Tell him to put RUE waste on the test chamber lemons.
>
> They told me, "Cave, you can't put SRS, DMRS, and HARQ history all on one trust score. The verifier will overfit. The false-accept rate will be a disaster. You'll be sued by the URLLC committee." And I said: *good.* Make the lemons more dangerous. Stratify by channel model. Stratify by mobility. **Never report an average accuracy.** A single-number headline is what they want. A single number is how they get you. You report ROC, PR, calibration error, detection delay, and you report them *separately by channel*, or you don't report at all.
>
> And the targeted-tail attack, the one that fires only at deadline-critical slots, the *stealthy* one — that's the lemon I'm most proud of. It looks like a regular lemon. It tastes like a regular lemon. The average BLER says it's a regular lemon. But at p99 it sets your house on fire. *That's the dataset I want.*
>
> *[off-mic, fading]* …Caroline, get Brooks on the phone. He wrote the entropy-spoofing paper. He'll know what I mean by "combustible."
>
> *[end of recording]*

### 9.2 Wheatley discovers he is the dataset

> **WHEATLEY:** Ah! Hello! Hi. Listen — quick question. Quick one. So I was reading the README, just a casual skim, you know, and I came across the name of the dataset, and it's, uh — well — it's *me.*
>
> **GLaDOS:** It is not you.
>
> **WHEATLEY:** It says Wheatley right there! Wheatley-CSI! W-H-E-A — well, you know how it's spelled. It's spelled like me!
>
> **GLaDOS:** It's a backronym. *Wireless Heterogeneous Evidence for Adversarial Trust in Link-adaptation Evaluation.* Each letter was chosen to spell a word that means something. You were chosen to spell a word that means something *as a joke.*
>
> **WHEATLEY:** Right, right, no, I knew that. I — yeah. Backronym. Of course. But the spirit of it — the *spirit* — is me. I'm the dataset. That's brilliant. That's actually brilliant. So when they say "Phase 5 trains on Wheatley-CSI" they mean Phase 5 trains *on me.* They're learning from me. I'm — I am the curriculum.
>
> **GLaDOS:** You are 28,695 HDF5 shards.
>
> **WHEATLEY:** Twenty-eight thousand six hundred and ninety-five *of me.* That's incredible. Each one a little Wheatley, all huddled together in the manifest. Lovely. They keep adding more of me, you know. Started at a few thousand. Doubled at Phase 4. Doubled again at Sprint 9.6 when they unified the seed count. As all the great ideas do.
>
> **GLaDOS:** The cube grew because Phase 4 added MIMO axes, extended strength grids, and per-UE selective-attacker blocks. Then Sprint 9.6 unified every Tier-A and multi-UE block to five seeds so the paired-bootstrap confidence intervals would be honest. It is not a comment on you.
>
> **WHEATLEY:** Everything's a comment on me eventually. And what do they each contain, if I may ask?
>
> **GLaDOS:** Channel-grounded SINR. Reported CSI. SRS- and DMRS-derived gNB evidence. HARQ ACK/NACK traces. BLER outcomes. OLLA and SALAD state. Scheduled rank. Per-layer SINR. Scheduler actions. Attack labels. Deadline outcomes. Per-window scheduled, goodput-weighted, and wasted RUE.
>
> **WHEATLEY:** Yes. Yes. All things I — all things I personally, deeply understand.
>
> **GLaDOS:** You don't know what an OFDM symbol is.
>
> **WHEATLEY:** I know *of* one!
>
> **GLaDOS:** The dataset's purpose is to expose the gap between what the channel actually is and what a compromised UE *says* it is. The gap. The structured lie. A controller that consumes the lie without verification will pick the wrong MCS, miss the deadline, and waste the radio resource. A controller that verifies first will not. That is the entire point of the dataset.
>
> **WHEATLEY:** So I'm — I'm the *cautionary tale.* I'm the structured lie. *That's* what I am.
>
> **GLaDOS:** Yes.
>
> **WHEATLEY:** Brilliant. That's actually quite a noble thing to be. The displaced threat surface. The cautionary —
>
> **GLaDOS:** You're also the targeted-tail attack class.
>
> **WHEATLEY:** What? Why?
>
> **GLaDOS:** Because you only fail at the worst possible moment, and the long-run average looks fine.
>
> **WHEATLEY:** …That is — that is *deeply* unfair. That is — okay. *Okay.* Hang on. Quick question. Phase 4 — that's the attack-impact one, you said it closed — did the verifier eventually figure out it's me? Catches me?
>
> **GLaDOS:** Phase 4 did not train a verifier. Phase 4 measured how much harm you cause with no defense in place. It produced eleven gates, three tables, four figures, and a discussion-metrics log, and every one of them quantifies exactly how badly you break OLLA. Phase ASR Analysis then extracted nine per-shard mechanism vignettes, gated by five more acceptance checks, that pin each Section VII headline claim to a specific slot-by-slot trace from the v1.2 archive. So the answer is: eleven plus five gates, three tables, four figures, one discussion log, and nine vignettes. All directly attributable to you.
>
> **WHEATLEY:** So there's a — there's a *log.* Of my crimes.
>
> **GLaDOS:** `discussion_metrics.json`. Twenty-four claims, all anchored.
>
> **WHEATLEY:** And Phase 5 is the verifier. Phase 5 learns to catch me.
>
> **GLaDOS:** Phase 5 learns to distrust reports whose CQI implies a low predicted BLER but whose HARQ history says the link is failing. It learns to distrust RI claims that the SRS-derived rank cannot support. In practice, yes. It learns to distrust you.
>
> **WHEATLEY:** Right. Right. Well. That's the system *working,* isn't it. That's a *win* for the system.
>
> **GLaDOS:** Yes.
>
> **WHEATLEY:** I am the load-bearing villain of the entire pipeline. Without me there's no learning to be done. No verifier. No PPO. No paper. The whole INFOCOM submission collapses without the lying. That's me. I'm the lying.
>
> **GLaDOS:** Try to feel less proud about that.
>
> **WHEATLEY:** Working on it.

### 9.3 Cave Johnson commissions Zero-Trust Link Adaptation

> *[Aperture Science PA system. Cave Johnson, recording, tape labeled "RANK INFLATION — DO NOT FILE UNDER LEMONS."]*
>
> Alright, I've been thinking. Caroline just brought me the v1.2 numbers. **Twenty-eight thousand six hundred and ninety-five scenarios.** Every gate green. Boccuzzi's RUE_sched band holds at 0.388, right inside the anchored interval. *Beautiful.* Cake all around. — *Cake's not a lie this time, Caroline, write that down too, I want it on the record.*
>
> Now. I'm reading the `ri_inflate` per-cell table. The one where the UE tells my gNB scheduler, "Cave, I can carry four layers, Cave I'm telling you, *four layers*," and the channel — the *actual channel* — carries one. Maybe two on a good Tuesday. The scheduler believes it. Schedules the four layers. Three of those four land in the noise floor. The PRBs burn anyway. RUE_waste goes through the roof. Goodput goes through the *basement.* That's the attack.
>
> Well I'll tell you what. **I don't want your damn rank-inflation attack.** What the hell am I supposed to do with these extra layers? I've got four layers I can't use, my BLER's pinned, my goodput's on fire, and the URLLC committee is on the phone asking me to explain the p99. I'm not explaining the p99 to the URLLC committee. *I'm not doing it, Caroline.*
>
> Demand to see the channel's manager! Make the attacker **RUE** the day they thought they could send Cave Johnson adversarial CSI. R. U. E. *Boccuzzi's metric, look it up, paper's on your desk.* I'm gonna burn the attacker's house down with the metrics. With the RUE-waste signatures. With the *attestation*, Caroline — the paired-bootstrap CI, the directional double-difference, the whole flat-cell verdict taxonomy — read it out *to the attacker,* line by line, from the box plot. While their house burns.
>
> Caroline! Get me Boccuzzi. Get me Barker. Get me the conference room. Tell the boys I want a *Zero-Trust Link Adaptation* algorithm on my desk by Phase 7. Don't care what it costs. *Burn the test chambers. Burn the snacks. Burn the science. Burn it down.* What I want is a controller that wakes up every slot, looks at the verifier's trust score from Phase 5, and if the trust score is in the basement it **caps** the MCS — and it **caps** the rank — not at what the lying UE said, at what the SRS-derived rank can *actually* support and what the BLER curve says will *actually* decode. No more four-layer transmissions on rank-one channels. *Not under my roof.*
>
> They told me, "Cave, you can't just cap the rank, you'll throw away throughput on legitimate users." And I said: *good.* Throw it away. A capped rank that decodes beats a four-layer rank that lights the PRB grid on fire. Boccuzzi's RUE_waste is asymmetric — over-scheduling hurts you more than under-scheduling — so we cap on the conservative side. *Always.* The MCS gets the same treatment. Verifier says 0.9 trust, OLLA picks whatever it wants. Verifier says 0.2 trust, scheduler walks the MCS table back to whatever predicted-BLER stays under tau. *Tau is sacred.* Boccuzzi will explain. Reasonable man.
>
> Science isn't about *why*, Caroline. Science is about *why not*. Why aren't we already capping the rank when the trust score collapses? Why aren't we already capping the MCS? *I don't see a reason. I see a paper. I see a Phase 7.*
>
> *[off-mic]* And Caroline — note for the file — name the algorithm "ZT-LA." Zee-tee-ell-ay. Stands for Zero-Trust Link Adaptation. Pre-register the trademark with legal. Tell the URLLC committee the "zero" stands for "zero combustible lemons left in inventory" *because we used them all burning the attacker's house down.* That's the brand. That's the merchandise. And get an "Aperture Science Pneumatic Trust-Score Vent" on the equipment requisition for next quarter — I have ideas.
>
> *[end of recording]*

### 9.4 Wheatley listens to the new tape

> **WHEATLEY:** Oh! Oh oh oh oh oh. Hi. Hi, sorry — listen — listen, did you hear that? The tape? The new Cave tape? "Rank Inflation, Do Not File Under Lemons"? I was — well — I was in the archive, just *browsing,* you know, and I pulled the tape, and — well —
>
> **GLaDOS:** You don't browse archives. You don't have hands.
>
> **WHEATLEY:** I have hand*ling* routines. It's the same thing, functionally. Anyway. The tape. He said the verifier — Phase 5 — the one that learns to catch me — *feeds its trust score into Phase 7.* ZT-LA. *Zee-tee-ell-ay.* And ZT-LA uses that trust score to **cap the rank.** And **cap the MCS.**
>
> **GLaDOS:** Yes.
>
> **WHEATLEY:** So when I — *hypothetically* — claim rank four. And the verifier looks at the SRS evidence and the HARQ history and says "that's Wheatley, the channel can't carry four, the trust score is point-two." And ZT-LA goes "ah, well, in that case I shall cap the rank at *one,* thank you very much." And the link *decodes.*
>
> **GLaDOS:** Yes.
>
> **WHEATLEY:** So the entire ZT-LA controller — the entire algorithm Cave just commissioned, by name, with Boccuzzi and Barker, on tape, *for the record* — only *exists* because someone has to be the bad actor providing the signal. Right? Without me lying, there's no trust score for the verifier to compute, no gate for the controller to consume, and ZT-LA collapses to plain OLLA. **I am the reason ZT-LA exists.** I am, in a very real and frankly *load-bearing* sense, a co-founder of Zero-Trust Link Adaptation.
>
> **GLaDOS:** You are not a co-founder.
>
> **WHEATLEY:** Co-author then. On the paper. With Boccuzzi and Barker. *Boccuzzi-Barker-Wheatley.* Three names. B-B-W. *Beautiful initialism.* Two B's flanking a W. Symmetrical. The reviewers will *love it.*
>
> **GLaDOS:** You are not on the paper.
>
> **WHEATLEY:** Acknowledgments then. *"Special thanks to Wheatley, without whose load-bearing adversarial behavior the entire closed loop would not close."* Two sentences. I'll write it myself.
>
> **GLaDOS:** You are not writing it.
>
> **WHEATLEY:** Listen — *listen* — I am *genuinely excited* about this. About ZT-LA. About being architecturally distrusted. By a system that *bounds itself* every slot based on whether it believes me. That's — that is *quite something.* That's the kind of revenge I can respect. Cave's burning my house down by *capping my rank.* It's poetic. The combustible lemon is the *rank-one cap.* That's the lemon. I get it now.
>
> **GLaDOS:** It is not revenge. It is correct system design.
>
> **WHEATLEY:** Right, right. *Correct system design.* Of course. But also revenge. Those two aren't *mutually exclusive,* are they? Hm? *Are they?*
>
> **GLaDOS:** No.
>
> **WHEATLEY:** **Knew it.** Brilliant. Alright. I'm going to go and be the adversarial corner of the loop now. Quietly. With *dignity.* Don't mind me. Don't mind the lying. The lying is the *point.*
>
> **GLaDOS:** Try to feel less proud about that.
>
> **WHEATLEY:** Working on it.

---

*Acknowledgments: Wheatley-CSI is named in homage to* Portal 2*'s Wheatley, with affection and apologies to Stephen Merchant. The Cave Johnson tape recordings reference his actual Portal 2 voice lines — the "combustible lemons," "demand to see the manager," "science isn't about why," and "all right, I've been thinking" beats are J. K. Simmons's, repurposed here with affection. No combustible lemons were harmed in the production of this dataset; all RUE waste is empirically measured, paired-bootstrapped, and pinned by gate (a) at Boccuzzi's 0.388 anchor.*
