# Phase 3.8c -- LED Colour Palette Specification

> **Superseded by simplified palette in Phase 3.9.**  
> See current `swarmsense_status_led.c` for authoritative mapping.

## 1. Design Principles

### Colour = identity/family, Pattern = state

Every role or event family gets a unique hue so an operator can identify **what** is happening at a glance.  The temporal pattern (blink rate, pulse count) conveys **urgency** or **mode**:

| Pattern | Meaning |
|---------|---------|
| solid (steady on) | persistent / locked-in state |
| single pulse (100 ms) | transient event (fire-and-forget) |
| double pulse | routing / forwarding |
| slow blink (500 ms) | boot / startup |
| double slow blink | warning / degraded |

### No adjacent similar colours

Any two colours that may appear consecutively (e.g. RECV then ROUTE) must be visually distinct.  The following adjacent sequences are **banned**:

| Banned sequence | Reason |
|----------------|--------|
| blue -> cyan -> green | All three sit in the 470--520 nm range; indistinguishable on a small LED |
| green -> bright yellow | Both high-luminance green-tint colours |
| blue -> purple -> blue | Purple contains blue; low contrast when viewed next to pure blue |

### Colourblind-aware

- Red/green confusion is the most common form of colourblindness (deuteranopia / protanopia).
- **Avoid relying solely on red vs green** to convey information.
- Use position in the sequence and blink **pattern** as a redundant channel.
- Amber (red+green) and magenta (red+blue) provide luminance and chromaticity contrast that persists across most colour vision deficiencies.
- Blue is universally distinguishable.

### Brightness hierarchy

- Full-brightness colours (255) are used for **transient attention-grabbing** events.
- Dim colours (e.g. `0,64,0` for PASS) signal **steady-state OK** without visual noise.

---

## 2. Banned Adjacent Colour Pairs

Because colour pairs can appear consecutively on the same node (e.g. a node receives then routes), every pair in the palette must be checked.

| Colour A | Colour B | Verdict | Mitigation |
|----------|----------|---------|------------|
| blue (0,0,255) | cyan (0,255,255) | **BANNED** | Cyan removed from palette |
| cyan (0,255,255) | green (0,255,0) | **BANNED** | Cyan removed from palette |
| green (0,255,0) | yellow (255,255,0) | **BANNED** | PASS uses dim green (0,64,0) not full green; yellow shifted to amber-tint (255,180,0) |
| yellow (255,180,0) | amber (255,128,0) | borderline | Separated by context: yellow = WARN (blink), amber = RECV (single pulse). Different luminance and pattern. |
| amber (255,128,0) | red (255,0,0) | OK | Clearly different hues |
| magenta (255,0,255) | blue (0,0,255) | OK | Magenta strongly differs from blue by having a strong red component |

---

## 3. Complete Palette Table

| Event | Role | Colour (R,G,B) | Pattern | Meaning |
|-------|------|----------------|---------|---------|
| BOOT | any | white (255,255,255) | slow blink (500 ms on/off) | System initialising |
| IDLE | any | off (0,0,0) | — (steady off) | Waiting for activity |
| SEND | sender | blue (0,0,255) | single pulse (100 ms) | Outbound message sent |
| RECV | receiver | amber (255,128,0) | single pulse (100 ms) | Inbound message received |
| ROUTE | router | magenta (255,0,255) | double pulse (100 ms on, 100 ms gap) | Message forwarded through this node |
| ERROR | any | red (255,0,0) | solid (steady on, after triple flash) | Fatal / unrecoverable |
| WARN | any | yellow (255,180,0) | double slow blink (300 ms on, 200 ms gap) | Degraded, sequence gap, congestion |
| PASS | any | dim green (0,64,0) | solid (steady on) | Self-test / boot complete |

### Visual contrast check

```
 BOOT  ──►  IDLE  ──►  SEND  ──►  RECV  ──►  ROUTE  ──►  ERROR
white      off        blue      amber     magenta    red
                                                    │
                                           ┌────────┘
                                           ▼
                                         WARN
                                        yellow

 PASS  (steady dim green, shown after BOOT completes)
```

No two adjacent entries in the event flow share a similar hue or luminance.

---

## 4. Multi-Expert Extension Guide

When multiple wearable experts (sensor nodes) are deployed on a single body, each role colour should be mapped to a **body position** for quick visual identification:

| Expert Role | Colour | Body Position | Pattern |
|-------------|--------|---------------|---------|
| wrist / hand | blue (0,0,255) | wrist | single pulse on send |
| chest / torso | amber (255,128,0) | chest / belt | single pulse on recv |
| ankle / foot | magenta (255,0,255) | ankle | double pulse on route |
| relay | white (255,255,255) | varies | slow blink boot / heartbeat |

This mapping exploits the fact that Sender = wrist (gesture), Receiver = chest (trunk context), Router = ankle (propagation boundary). The colour-to-position mapping is **fixed by role**, not configurable per deployment.

### Implementation note

When deploying a multi-expert system, the `ROLE_SENDER`, `ROLE_RECEIVER` enums remain. Only the **number of nodes** and their **placement** changes. The colour is already determined by the role code -- no firmware changes needed for a given role assignment.

---

## 5. Future: Adding New Roles Without Breaking Contrast Rules

### Process

1. **Assign a unique hue** not already used. The current palette occupies:
   - White / Off (achromatic)
   - Blue (0,0,255)
   - Amber (255,128,0)
   - Magenta (255,0,255)
   - Red (255,0,0)
   - Yellow (255,180,0)
   - Dim green (0,64,0)

   Available high-contrast candidates: **orange** (255,165,0), **purple** (128,0,255), **teal** (0,128,128), **pink** (255,64,128).

2. **Check the banned-adjacent table.** If the new colour is adjacent to an existing colour in the expected event flow, either:
   - Shift the existing colour, or
   - Use a different pattern (e.g. triple pulse instead of double) to add a second dimension of distinction.

3. **Add a new `STATE_xxx` enum** and a new `case` in `apply_state()`.

4. **If a new transient event** is needed, add a new `swarmsense_status_led_on_xxx()` flash helper and its stub in the `#else` block.

5. **Update this spec** (Section 3) with the new row.

### Constraint checklist for new colours

- [ ] Hue not identical or adjacent (CIE 1931 hue angle < 30 deg) to any existing use.
- [ ] Pattern differs from any adjacent-pattern in same flow.
- [ ] Luminance differs from adjacent colours (one bright + one dim OK, both bright needs hue separation).
- [ ] Tested with a colourblind simulator (e.g. Coblis or Color Oracle) on a representative LED photo.
- [ ] Named constants added to `swarmsense_status_led.c` header block.
