# Bad Time Simulator (Jcw87, Construct 2): mechanics spec

Source: `third_party/c2-sans-fight` (rev 0bb6afe). Cross-checked against the compiled export `third_party/c2-sans-fight-export` (rev a1732fc). In the export, all 23 CSVs are byte-identical after CR stripping, and the key constants in `data.js` are identical (180/30/150/750/480, the 0.033 damage gate, the KR table).

Conventions in this doc:
- "Battle.xml / group X" names a Construct 2 event group. A flattened, readable dump of the event sheets was generated during this research. It is not kept in the repo; regenerate it from the XML if needed.
- C2 compare-op codes are 0 `=`, 1 `!=`, 2 `<`, 3 `<=`, 4 `>`, 5 `>=`.
- C2 trig (`sin`, `cos`, `angle`) works in **degrees**.
- Several events and conditions in Battle.xml are marked `disabled="1"`. The engine ignores them, and they are called out below where they matter.
- Confidence tags: [EXACT] read directly from the source. [ENGINE] depends on C2 runtime semantics I know but did not trace in minified code. [UNKNOWN] means a best guess.

---

## 0. Per-tick update order (needed for exact reimplementation)

C2 runs behaviors first, then the event sheet top to bottom. Included sheets run inline, at the point where they are included. Battle.xml includes, in order: InputManagement, Fonts, Items, Timeline, AttackLoader, RPGText, Menus. Then Battle's own groups run.

Each tick:
1. **Behaviors** [ENGINE]: `PlayerHeart` CustomMovement moves by (dx,dy)*dt. Stepping is "horizontal then vertical", 1 px per step. Each step fires `On horizontal/vertical step` (collision handling, §3). `Platform1` CustomMovement moves by (dx,dy)*dt with no stepping.
2. **Input** (InputManagement.xml): `Last* = current`, then the current values are re-read. Edge "pressed" = `X > LastX`; edge "released" = `X < LastX`.
   - Up = ↑ or W; Down = ↓ or S; Left = ← or A; Right = → or D.
   - Confirm = Z or Enter; Cancel = X or Shift; Menu = C or Ctrl.
3. **Timeline VM** (§2): executes all due script lines, then `T += dt`. Hazards spawned here move in the same tick, because step 4 comes after.
4. **Battle groups, in order**:
   - Menus.
   - Platforms: Platform2 follows Platform1; Reverse bounces.
   - PlayerMovement: sets the heart velocity used by the *next* tick's behavior step; applies gravity.
   - Bones: move, then despawn.
   - BoneStab.
   - GasterBlasters.
   - MenuBones.
   - CombatZone tick: box resize, then the heart is clamped into the box.
   - Sans animation.
   - **PlayerDamage**: collision test, KR drain, death.

**Timestep**: dt is wall-clock time. C2 clamps it: dt > 0.5 s becomes 0; otherwise dt ≤ 1/30 (`minimumFramerate = 30`). Source: c2runtime.js, `.5<this.df?this.df=0:this.df>1/this.Eq&&(this.df=1/this.Eq)` with `this.Eq=30`. In a browser this normally means dt ≈ 1/60. **Recommendation: simulate at a fixed dt = 1/60.** All script values are in seconds and px/s. The docs say "Undertale value × 30 = px/s".

Several mechanics are frame-rate dependent: Gaster lerp and leave speed, the damage gate, and the beam growth floor(). These are flagged where they come up.

---

## 1. Units, screen, combat zone

| Item | Value | Source |
|---|---|---|
| Screen / layout | 640 × 480 px, origin top-left, y down | caproj `<window-size>`; BattleScreen.xml layout size |
| Box object | `CombatZone`, a 9-patch with hotspot (0,0) (X,Y = top-left), so BBoxLeft = X and BBoxRight = X + W | BattleScreen.xml (layer Overlay) |
| Box rect at layout start | (32,240)–(608,384), invisible, never used in play | BattleScreen.xml |
| **Default / menu box** | **L,T,R,B = 33,251,608,391** (575 × 140). Restored after every attack by `BattleMenuEnable(1)` → `CombatZoneResize(33,251,608,391,"MenuBattle")` | Battle.xml / BattleMenu |
| Border | 4 solid strips (`CombatZoneBorder`, Solid behavior), **5 px thick, inside the box rect**: [L,L+5], [R-5,R], [T,T+5], [B-5,B] | Battle.xml / CombatZone, `CombatZoneTick` |
| Heart clamp | Every tick, *if the heart overlaps the box*: heart bbox (16×16) is pushed inside the border. **Heart centre ∈ [L+13, R-13] × [T+13, B-13]** | `CombatZoneTick` |

**Hazards are never clamped or culled by the box.** Clipping is visual only: BoneV and BoneStab sit on layer `CombatZoneClipped`; BoneH sits on `CombatZone`, which is not even visually clipped. Collision is world-space. Because the heart is confined to the box, only hazard geometry inside the box can matter.

**CombatZoneResize(L,T,R,B[,FinishAction])** [EXACT]:
- Stores the targets, sets `EndResize = FinishAction` (`""` if omitted, which overwrites any pending one), and makes the box visible.
- Each tick, **each of the 4 edges independently** moves toward its target by `min(ResizeSpeed*dt, |edge-target|)`. This is linear, not proportional.
- When all 4 edges equal their targets and `EndResize != ""`, it calls that function once (usually `TLResume`) and clears it.
- Scripts use `CombatZoneResize ...,TLResume` followed by `TLPause`. The script then waits for the resize to finish, and T does not accumulate during the wait.

**CombatZoneResizeInstant(L,T,R,B)**: sets the rect immediately and runs the tick, which clamps the heart. The docs call this "CombatZoneResizeAuto", but **the real command name is `CombatZoneResizeInstant`**.

**CombatZoneSpeed(v)**: `ResizeSpeed = int(v)` px/s.
- Reset to **480** at every StartAttack and EndAttack (`ResetVars`).
- Every attack starts from the menu box, so its opening resize takes max-edge-distance / 480 s. Examples: to (133,251,508,391) takes 0.208 s; to (241,226,406,391) takes 0.433 s.

---

## 2. Script VM (Timeline.xml)

**Parsing** [EXACT]:
- The file is split on `\n`. Each line is split on `,`. There is no quoting and no header.
- Lines are **1-based** (CSV line 1 = Line 1).
- Column 0 = delay (float). Column 1 = command. Columns 2–10 = up to 9 args.
- Labels: if column 1 starts with `:`, then `Label[name] = line` (recorded at load). A label line is a no-op, **but its delay is still honoured**.
- `$Name` substitution happens on *every* column, the delay included (for example `$Wait1,SansSlam,...` in sans_final).
- Substitution happens when the line is **loaded**, which is immediately after the previous line executes, in the same tick. Effectively this is the value at execution.
- Unknown variables become `""`, which `float("")` treats as 0.
- Preset variable: `pi`. The variable store is cleared on every `TLPlay`.

**Timing** [EXACT]. State: `Line=1, T=0, Running=1`. Each tick:

```
while Running>0 and 1<=Line<=nLines and T >= delay(Line):
    if cmd doesn't start with ':' : call cmd(args)   # may change Line / Running
    T -= delay(Line_at_load)      # residual carries over, so no drift
    Line += 1; load(Line)
    if ++RunCount > 1000 (per tick): panic -> EndAttack   # sans_final peaks at 923 lines in one tick
if Running>0: T += dt
```

- **Column 0 is a delay relative to the previous executed line.** Delays accumulate along the executed path, jumps included.
- `TLPause` sets Running=0. The rest of the current line still completes (Line advances), and T stops accumulating. `TLResume` sets Running=1.
- The script also ends silently if Line runs past the end; the attack itself ends only on `EndAttack`.
- On `TLPlay`, line 1 (delay 0) runs on the **next** tick. In general, a line at cumulative delay D runs on the first tick where the accumulated T ≥ D.

**Jumps** [EXACT]. Targets are a **1-based absolute line number** or a label name (matched with regex `^[0-9]+$` → number, otherwise label lookup). An unknown label panics.
- Every conditional jump has operand order **(target, a[, b])** and compares numerically with `float()`.

| Cmd | Jumps when |
|---|---|
| `JMPABS t` | always |
| `JMPREL n` | always: `Line += n`, relative to the JMPREL line itself (n=1 = next line, so a no-op) |
| `JMPZ t,a` | a == 0 |
| `JMPNZ t,a` | a != 0 |
| `JMPE t,a,b` | a == b |
| `JMPNE t,a,b` | a != b |
| `JMPL t,a,b` | a < b |
| `JMPNL t,a,b` | a >= b |
| `JMPG t,a,b` | a > b (the docs text is wrong; the code is correct) |
| `JMPNG t,a,b` | a <= b |

**Math** (results stored as numbers) [EXACT]:

| Cmd | Effect |
|---|---|
| `SET v,x` | stores x raw (string or number) |
| `ADD`/`SUB`/`MUL`/`DIV v,a,b` | float arithmetic |
| `MOD v,a,b` | JS `%`; the sign follows a |
| `FLOOR v,x` | `floor(x)` |
| `DEG`/`RAD` | unit conversion |
| `SIN`/`COS v,deg` | **degrees** |
| `ANGLE v,x1,y1,x2,y2` | atan2 in degrees, range (-180,180] |
| `RND v,n` | **`floor(random()*int(n))` → uniform integer in 0..n-1** |
| `GetHeartPos vx,vy` | heart centre at execution time |
| `Debug` | `timescale = 0` (freezes the game; unused) |

**Non-gameplay commands**:
- These take **zero time** and do not pause: `Sound`, `Music`, `SansAnimation`, `SansBody`, `SansTorso`, `SansHead`, `SansSweat`, `SansX`, `SansRepeat`, `SansEndRepeat`. Sans visuals only; Sans has no hitbox in attacks.
- **`SansText` pauses the timeline** (`TLPause`) until the player dismisses the bubble. Text types at 30 chars/s; Confirm closes it once fully typed; Cancel skips typing. Then `TLResume` runs. Used only in sans_intro (lines 3 and 39). **For the sim, treat it as zero-time.** Hazards keep moving while text is up.
- **`BlackScreen 1`**: opaque overlay. **Destroys all `Attack9Patch` and `AttackSprite` instances**: bones, bone stabs and warnings, platforms, and Gaster blasters together with their beams (container). Hides the box visually only; the clamp still applies. Unpauses music. **It does not pause the timeline and does not freeze the heart**, which keeps moving but is hidden.
- **`BlackScreen 0`**: removes the overlay.

**EndAttack**:
- Destroys all bones, stabs, platforms and blasters.
- Freezes the heart (CustomMovement disabled; it stays visible).
- `ResetVars`, then box → menu rect, then the menu or the next attack (§6).

---

## 3. Heart

**Shapes** [EXACT]:
- `PlayerHeart` sprite is 16×16, hotspot at the centre, full-box collision poly. It is used **only for solids**: border and platforms.
- **Damage hitbox = `PlayerHitbox`, a 4×4 square** with bbox collision, re-centred on the heart each tick (Battle.xml / PlayerDamage; System.xml instance; texture 4×4).
- The `Pick overlapping point(heart centre)` conditions on the damage events are disabled, so the 4×4 box alone decides hits.
- `PlayerHeart` angle is 90° in red mode. In blue mode the angle = gravity direction (0 = right, 90 = down, 180 = left, 270 = up).

### Red mode (`HeartMode 0`)
- Velocity is set every tick from input: `dx = ±HeartSpeed` (or 0 if Left == Right), and `dy` likewise.
- **HeartSpeed = 150 px/s, or 75 while Cancel (X/Shift) is held.**
- **No diagonal normalisation**: diagonal speed = 150·√2.
- It still collides with border solids, and with one-way platforms as if gravity were down (angle 90). No red attack has platforms.

### Blue mode (`HeartMode 1`; resets gravity to down, angle 90)

Let `v` = velocity component along gravity (+ = falling).

**Gravity**: applied only if the heart is **not** "solid" at an offset of 0.2 px along gravity (§ solid test below). Then `v += g*dt`, where g depends on v:

| v range (px/s) | g (px/s²) |
|---|---|
| v ≤ −120 | 180 |
| −120 < v ≤ −30 | 450 |
| −30 < v ≤ 15 | 180 |
| 15 < v < 240 | 540 |
| **v ≥ 240** | **0** (local var defaults to 0, so natural falls saturate at about 240–252 px/s) |

- After that, the clamp `v ≤ MaxFallSpeed` applies (only while airborne).
- **MaxFallSpeed defaults to 750** and is reset to 750 at every attack start. `HeartMaxFallSpeed n` sets `int(n)`. Values < 240 also cap normal falls. Negative values push the heart *backwards* (used in sans_final).

**Jump**:
- Trigger: on the **press edge** of the key opposite to gravity, if solid at 1 px along gravity.
  - gravity down → Up
  - gravity up → Down
  - gravity right (0) → Left
  - gravity left (180) → Right
- Effect: `v -= 180`. HEART_JUMP_STRENGTH = 180.
- **Variable height**: on the **release edge**, if v < −30 then v = −30. HEART_JUMPHOLD_CUTOFF = 30.
- Full jump from rest: peak about 70 px, apex at 0.70 s, airtime about 1.30 s back to the same height (60 Hz). A tap gives a very small hop.

**Lateral movement**:
- The lateral velocity is zeroed every tick, then ±HeartSpeed (150, or 75 with X) is added from Left/Right (gravity up/down) or Up/Down (gravity left/right). Same as red; not normalised.

**Platforms**:
- Platforms carry the heart only for gravity up or down. The heart is on a platform when it overlaps Platform1 at 0.5 px along gravity and the one-way conditions below hold. Then heart velocity = platform velocity (+ lateral input), and Y is snapped to `plat.top − 8.05` (gravity down) or `plat.bottom + 8.05` (gravity up).
- The equivalent code for gravity left/right is disabled, so platforms do nothing in those directions.

**Solid test** `HeartCheckSolid(ox,oy)` (heart 16×16 bbox shifted by the offset):
- (a) It overlaps any border strip, or
- (b) **one-way platform**: it overlaps Platform1 **and**
  - gravity down (angle 90): `plat.Y > heart.Y` and `heart.dy ≥ plat.dy` and `heart.bottom ≤ plat.top + 2`
  - gravity up (270): mirror image (`plat.Y < heart.Y`, `heart.dy ≤ plat.dy`, `heart.top ≥ plat.bottom − 2`)
  - The 0° and 180° platform cases are disabled.

**Step collisions** [ENGINE]:
- On every 1 px horizontal or vertical step, if `HeartCheckSolid(0,0)`: the speed on that axis becomes 0 and stepping stops with `Stop stepping(0)` (believed to mean "return to old position", i.e. before the step).
- If the `Slammed` flag is set, the flag is cleared at the same moment and, if |speed| ≥ 330: shake, plus **1 damage if `SlamDamage` is on and HP > 1** (it can never kill).

**HeartTeleport x,y**: sets the centre to `int(x),int(y)` and makes the heart visible. **Velocity is not reset.**

**SansSlam d** (d ∈ 0..3; 0 = right, 1 = down, 2 = left, 3 = up):
- Forces blue mode with gravity angle d·90.
- Sets the full velocity to `MaxFallSpeed` along gravity; the lateral velocity becomes 0. Sets `Slammed`.
- Because v ≥ 240 means g = 0, the heart flies at a **constant MaxFallSpeed** until it hits the wall, then stays blue with that gravity.

**SansSlamDamage b**: toggles slam damage. Reset to 0 at every attack start. Only sans_final enables it (line 160).

**Start positions**: every script teleports the heart. The usual spots are (320,376) on the floor for blue and (320,304) in the centre for red. The layout default is (320,320).

---

## 4. Damage, KR, hits

PlayerDamage group [EXACT]:

**Global gate**: hit tests run only if `LastDamageTime < time − 0.033`. That allows **at most one hit per about 1/30 s** (every 2nd tick at 60 Hz, every tick at 30 Hz).
- The test runs once per family: AttackSprite, AttackTiled, Attack9Patch. Up to 3 hits are possible in one tick (rare).
- **There are no other i-frames.** Continuous contact gives about 30 hits/s.

**Hit condition**: the 4×4 `PlayerHitbox` overlaps a hazard with `Damage > 0`.

| Family | Members | Rule |
|---|---|---|
| AttackSprite | GasterBlaster (skull, Damage 0 → harmless), MenuBoneLeft/Bottom (menu only) | always hits; also requires the heart to be visible |
| AttackTiled | GasterBlastHit (beam) | always hits |
| Attack9Patch | BoneH, BoneV, BoneStabH/V; Platform1/2 and BoneStabWarn have Damage 0 | Color 0 (white): always. **Color 1 (blue): only if the heart "is moving"**. **Color 2 (orange): only if not moving** |

**"Is moving"** [ENGINE] is velocity-based: CustomMovement `dx != 0 or dy != 0`. Velocity is set from input after the step, so:
- Holding any direction (even into a wall) counts as moving.
- In blue mode, standing idle on the floor or on a static platform does not count.
- Jumping or falling counts as moving.
- **Riding a moving platform counts as moving.**
- Only BoneV/BoneH can be coloured, and only through their 6th arg. The Repeat and Sine variants always produce white bones.

**On hit**: `DamagePlayer(Damage, Karma)`:
- `HP -= Damage` (always 1).
- `KR += Karma`. Karma is **6 for bones and stabs, 10 for beams** on the first hit by a given instance. After that, that instance's Karma becomes **2**.

**KR rules, each tick**:
- Clamp `KR ≤ 40`. If `KR ≥ HP`, then `KR = HP − 1`.
- If KR > 0 and HP > 1: `KR_T += dt`. When `KR_T` reaches the interval for the current KR, then `KR -= 1; HP -= 1; KR_T = 0`:

| KR | Interval (s) |
|---|---|
| ≥ 40 | 0.033 |
| ≥ 30 | 0.066 |
| ≥ 20 | 0.166 |
| ≥ 10 | 0.5 |
| else | 1.0 |

- KR is the drain-pending part of HP. It can never take HP below 1.
- HP is clamped to `MaxHP`.

**HP** = **92** max (Globals.xml), LV 19.
- Death when `HP ≤ 0`, which in practice only happens from a direct hit at HP = 1. Death stops the timeline and returns to the menu.
- Slam damage and menu bones cannot kill.

**No-hit definition for the sim**: count `DamagePlayer` calls (hazard collisions). Exclude slam damage: it is unavoidable in sans_final (38 slams with SlamDamage on; the 35 at ≥330 px/s cost up to 35 HP) and is not a "hit".

---

## 5. Hazards (Battle.xml groups Bones, BoneStab, GasterBlasters, Platforms)

All position and size args go through `int()` (truncation [UNKNOWN for negative non-integers; ≤1 px]). Speeds are ints (`int(Speed)`).

Direction: 0 = +x (east), 1 = +y (down), 2 = −x, 3 = −y. Velocity = `(cos(d·90), sin(d·90)) · Speed`.

### BoneV x,y,h,dir,speed[,color] / BoneH x,y,w,dir,speed[,color]
- Axis-aligned rectangle, **(x,y) = top-left**, hotspot (0,0).
  - BoneV = **10 wide × h tall** → [x, x+10] × [y, y+h].
  - BoneH = **w wide × 10 tall** → [x, x+w] × [y, y+10].
- 9-patch bbox collision: the end knobs are inside the same 10 px rect (texture is 10×24 / 24×10).
- Damage 1, Karma 6. Color: 0 white, 1 blue, 2 orange (default 0).
- Moves every tick (events, after the VM) by `speed*dt` along dir.
- **Despawn only on leaving the layout in its direction of motion**: dir 0 when x > 640; dir 1 when y > 480; dir 2 when x < −w; dir 3 when y < −h.
- Speed-0 bones persist until BlackScreen or EndAttack. No despawn on leaving the box.

### BoneVRepeat sx,sy,h,dir,speed,count,spacing / BoneHRepeat (same, w)
- **All `count` bones are spawned at once.** Bone i (0-based) at `(sx,sy) − (cos,sin)(dir·90)·spacing·i`: a train trailing *behind* the first bone, opposite to the motion.
- Time between bones passing a point = spacing/speed.
- Color is always white (the arg is not forwarded).

### SineBones count,spacing,speed,height
Uses the box at call time.
- **Direction**: spacing > 0 → `x_i = R + spacing·i`, dir 2 (moving left). spacing < 0 → `x_i = L + spacing·i`, dir 0 (moving right).
- `s_i = floor(sin(i/3 rad)·28)`.
- Top bone: `BoneV(x_i, T+6, height + s_i)`.
- Bottom bone: `y2 = T+6+height+s_i+39`, then `BoneV(x_i, y2, (B−5) − y2)`.
- The gap is always **39 px**, centred on a sine path. White, same speed.

### BoneStab dir,dist,warn,stay (dir 0..3 = the wall it comes from: 0 right, 1 bottom, 2 left, 3 top)

1. **Warning**: a harmless rectangle (Damage 0), drawn with the box at call time.

   | dir | size | position (top-left) |
   |---|---|---|
   | 0 | (dist−3) × (H−16) | x = R−8−w, y = T+8 |
   | 2 | (dist−3) × (H−16) | x = L+8, y = T+8 |
   | 1 | (W−16) × (dist−3) | x = L+8, y = B−8−h |
   | 3 | (W−16) × (dist−3) | x = L+8, y = T+8 |

   `warn -= dt` each tick. On the tick it equals 0, the warning is replaced by the stab.

2. **Stab** (BoneStabV for dir 1/3, BoneStabH for dir 0/2): Damage 1, Karma 6, always white.
   - Spans the **full box** along the wall: x = L, width W (or y = T, height H).
   - Thickness = dist + 8.
   - Starts hidden: its leading edge sits at the inner border line (B−5, T+5, R−5 or L+5).
   - Moves inward at **10·dist px/s** (always 0.1 s) to its rest position. At rest the leading edge is **`dist` px inside the inner border line**:
     - dir 1: top edge at B−5−dist.
     - dir 3: bottom edge at T+5+dist.
     - dir 0: left edge at R−5−dist.
     - dir 2: right edge at L+5+dist.
   - An overshoot snaps it to rest.
   - Then `stay` counts down. At 0 it reverses at the same speed. It still damages while retracting, and is fully behind the inner line 0.1 s later. It is destroyed once outside the layout.
   - Heart reach: for dir 1, the heart centre must satisfy cy < B−7−dist to avoid it (4×4 hitbox).

### GasterBlaster size,sx,sy,ex,ey,endAng,spinTime,blastTime

- **Skull** (harmless; image 57×44):
  - size 0: width ×2, height ×1
  - size 1: ×2 both
  - size 2: ×3 both
  - Beam scale `S = height/44/2` → **0.5 / 1 / 1.5**.
- **Spawn**: at (sx,sy) with Ang = 90 (pointing down). If (sx,sy) == (ex,ey), the angle is set to endAng immediately.

**States**:
1. **ENTER**: each tick `x += (ex−x)·10·dt`, likewise y and Ang. Each one snaps when |diff| < 3 (px or degrees). This is plain numeric angle interpolation, not shortest path.
   - Arrival when all three equal their targets. At 60 Hz this takes about 0.33 s for 100 px and 0.43 s for 300 px. The 90°→endAng turn takes up to about 25 ticks.
   - Frame-rate dependent: the factor per tick is (1 − 10·dt).
2. **WAIT**: `Timer = spinTime` counts down **only after arrival**. "SpinTime" is really a post-arrival delay.
3. **FIRE**: animation, then `Timer = 0.1` s.
4. **LEAVE**: the beam turns on (beam Damage 1, Karma 10).
   - The skull accelerates backwards (opposite its angle). `LeaveSpeed += 30` **per tick**, which is frame-rate dependent: 1800 px/s² at 60 Hz. The speed resets to 0 whenever the skull is outside the layout.
   - **Beam geometry follows the skull**, so its origin recedes along the beam axis.
   - Total spawn-to-beam ≈ travel + spinTime + 0.1 s.

**Beam** (GasterBlastHit, TiledBg):
- A rectangle **1000 px long** starting at `skull + (cos,sin)(angle)·70·S`, centred on the skull's axis (hotspot (0,0.5)), rotated by the skull angle.
- **Hit thickness = 0.75·BaseSize.** Visual thickness = BaseSize + sine wobble (visual only).

`t` = time since fire (`GasterBlast1.Timer`), m = 1/2/3 for size 0/1/2, BT = blastTime:

| Phase | BaseSize |
|---|---|
| t < 4/30 | `+= floor(35m/4)·30·dt` (8/17/26 per 1/30 s) |
| 4/30 ≤ t < 4/30+dt | set to **35m** (35/70/105), so full hit thickness is 26.25 / 52.5 / 78.75 px |
| t > 5/30 + BT | `*= 0.8^(30·dt)`; opacity = 100 − ((t−BT)·30 − 5)·10 |

- **The beam damages from fire until opacity ≤ 80, i.e. t ≥ BT + 7/30 s.** Damage window ≈ [0, BT + 0.233 s], with thickness ramping 0→full over the first 4/30 s and shrinking slightly during the last 2/30.
- The skull and beam are destroyed when BaseSize ≤ 2 (about 0.43–0.6 s after the fade starts).

### Platform x,y,w,dir,speed[,reverse] / PlatformRepeat sx,sy,w,dir,speed,count,spacing
- Platform1: 9-patch, **(x,y) = top-left, w × 7 px**, Damage 0. Platform2 is a visual strip at y−4.
- CustomMovement velocity = speed along dir (no stepping). **One-way**: solid only from the gravity side (see §3).
- Not destroyed off-screen; they live until BlackScreen or EndAttack.
- **reverse = 1**: when its bbox reaches the outer box edge in its direction of motion, it flips. Dir 0: `right ≥ R`. Dir 1: `bottom ≥ B`. Dir 2: `left ≤ L`. Dir 3: `top ≤ T`. It then ping-pongs between those edges.
- PlatformRepeat spaces platforms the same way as BoneRepeat (trailing train) and never sets reverse.
- Readme known issue: in platforms4 the platform should accelerate from 0 but starts at full speed.

### Others
- `HeartMode`, `HeartTeleport`, `HeartMaxFallSpeed`, `SansSlam`, `SansSlamDamage`: see §3.
- `SansRepeat` / `SansEndRepeat` / `SansX`: Sans sprite only. MenuBones only exist in the Normal-mode menu.

---

## 6. Fight structure (Battle.xml `StartAttack`, `EndAttack`; MainMenu.xml)

**Start**: the battle begins with **sans_intro** (`AttackLoadFinished` → `StartAttack`). HP = 92 is set when Normal mode is chosen from the menu.

**Attack selection** (`StartAttack`). It uses `SansLegs.NextAttack` (index into the current list, +1 per attack) and `HitAttempts` (number of FIGHT presses that Sans dodged).

| Condition | Attacks |
|---|---|
| HitAttempts < 13 | fixed: intro, bonegap1, bluebone, bonegap2, platforms1, platforms2, platforms3, platforms4, platformblaster, platforms4hard, bonegap1fast, boneslideh, bonegap2, platformblasterfast. Then **forever `choose(bonegap1fast, bonegap2, boneslideh, platformblasterfast)`** (uniform) |
| HitAttempts == 13 | sans_spare (an empty 0.3 s turn: "Sans is taking a break"). NextAttack is reset to 0 |
| 14 ≤ HitAttempts ≤ 22 | fixed: multi1, randomblaster1, multi2, bonestab1, bonestab2, randomblaster2, boneslidev, multi3, bonestab3. Then forever `choose(bonestab3, multi3, randomblaster2)` |
| HitAttempts > 22 | sans_final. After its EndAttack: "huff... puff..." → you win → main menu |

**Between attacks (Normal mode)**:
- Box resizes to the menu rect, then the FIGHT/ACT/ITEM/MERCY menu. **Every menu action starts the next attack.**
- FIGHT + Confirm: Sans dodges (about 1.9 s animation) and `HitAttempts += 1`.
- ITEM: heals. Items: Pie 99, I.Noodles 90, Steak 60, L.Hero 40 ×5.
- The menu itself is not timed. HP and KR carry across attacks.
- So the full no-cheese fight is 14 FIGHT turns to reach phase 2, 23 to reach the final.

**Modes** (Globals `SimulatorMode`; MainMenu.xml):
- **Endless** (`MODE_ENDLESS`): no menu. After EndAttack the box resizes back to (33,251,608,391) at 480 px/s, then the next attack starts immediately.
  - Stage 0 = the phase-1 list then its random pool forever.
  - Stage 1 = `HitAttempts = 15` → the phase-2 list then its pool forever.
  - Ends only on death.
- **Practice** (`MODE_PRACTICE`): no menu. The attack index = `PracticeAttack`. HP is restored to 92 and KR = 0 at each start.
  - Fail (attack aborted) if `HP − KR < 60`. For the final the threshold is 2, and the check is skipped while SlamDamage is on.
  - On success it advances: phase 1 0..13, then phase 2, then final.
- **Single attack** (`MODE_SINGLE`): replays one chosen CSV forever. HP persists. X quits.
- **Normal**: as above.

**Randomness**: only `RND` in scripts and `choose()` for the post-sequence pools. Sans head and torso choices are cosmetic. The sequence is otherwise fully deterministic.

---

## 7. The 23 scripts

Times: `script` = sum of executed delays (my own re-implementation of the VM; random scripts sampled 300×). Not included:
- the opening resize wait (`rw`, from the menu box at 480 px/s)
- intro's 2 SansText pauses
- blasters that are still firing at EndAttack

"Aim" = uses GetHeartPos. Box = L,T,R,B. Heart: R = red, B = blue.

| Script | Box | Heart | What happens | Hazards | Time | RND / aim |
|---|---|---|---|---|---|---|
| sans_intro | 239,226,404,391 instant | R → slam down → R | Blackout flash; slam down + bottom BoneStab (dist 54, warn 0.167, stay 1); red at +0.7 s; SineBones (20, spacing −24, from left, 360 px/s, h 25); 3 waves of 4 size-1 blasters (+ and × patterns, spin 0.333, blast 0.267); 2 size-2 blasters from left/right at y 306 (spin 0.667, blast 0.5) | Stab, Sine, GB×14 | 8.93 s + 2 text pauses | none |
| sans_bonegap1 | 133,251,508,391 | B (320,376) | Two converging trains (8 each, 180 px/s, spacing 120): top bones 257–352 + floor bones 366–386 from both sides; must hover with cy∈(354,364) | BoneVRepeat×4 | 6.6 (rw 0.21) | none |
| sans_bonegap1fast | same | B | Same, 210 px/s, spacing 133, starts at 0.4 s | BoneVRepeat×4 | 6.4 | none |
| sans_bluebone | same | B | From right at 300 px/s: 3× (blue bone y 286–386, then white floor bone 366–386 0.233 s later); then from left 3× (white then blue); blue = stand still, white = jump | BoneV×12 (6 blue) | 6.37 | none |
| sans_bonegap2 | same | B | Loop until Total ≥ 150: random gap pairs. HeightB∈{20,30,40,60}, gap always 18 px (top bone to 368−HB, floor bone from 386−HB). Left and right bones meet at x=320 at t=(Total+32)/30 s. Speeds {180,240,300} (40 → 240 both; 60 → 210 both) | BoneV pairs (~16) | 7.0 | RND |
| sans_platforms1 | same | B | Platform (15,346,w61) right 120; floor train 15×(h40 at y356, spacing 41, 120 px/s); more platforms at 150, 180; three 45-high ceiling bones at 210, then full-height (95) ceiling bone at 270 | Platform×3, BoneVRepeat, BoneV×4 | 8.3 | none |
| sans_platforms2 | same | B | Right-to-left platforms (various y 296–346, 60–150 px/s) over floor train 15×(h40, spacing 58); ceiling and wall bones; final tall bones 90 and 240 px/s | Platform×7, BoneV×6, Repeat | 9.8 | none |
| sans_platforms3 | same | B | Two platform conveyor lines (5×w121 at y346 leftward, 4×w161 at y306 rightward, 120 px/s); 16 × random one of 3 bones every 0.5 s (ceiling from right, mid from left, floor from right) | PlatformRepeat×2, BoneV×16 | 8.0 | RND |
| sans_platforms4 | 113,231,548,391 | B on platform (175,327) | Reversing platform (151,336,w41, 90 px/s); floor train 60×h40 (60 px/s, spacing 15 → solid floor); 3 vertical columns of bones moving up/down (11–13 bones, 85–95 spacing, 90–120 px/s) | Platform(rev), BoneVRepeat×4 | 7.3 | none |
| sans_platforms4hard | same | B | Same with platform w31 and tighter columns (spacing 65/90) | same | 7.3 | none |
| sans_platformblaster | 133,251,508,391 | B | Platform trains (8×w51 at y346 leftward, at y306 rightward, 120 px/s); 5 × [size-0 blaster from left to (73,Y) firing right; 0.9 s; from right to (563,Y) firing left; 0.9 s], Y∈{285,325,365}, spin 0.567, blast 0.1 | PlatformRepeat×2, GB×10 | 9.0 | RND |
| sans_platformblasterfast | same | B | Same, 6 rounds, 0.7 s spacing | GB×12 | 8.4 | RND |
| sans_boneslideh | same | B | Floor train from left (8×h20, spacing 76, 120 px/s) vs ceiling train from right (8×, y257–364); stay on floor under ceiling bones, jump floor bones | BoneVRepeat×2 | 7.7 | none |
| sans_boneslidev | 241,226,406,391 | R (320,304) | Horizontal bones: from top x130–330 moving down, from bottom x330–530 moving up (7 each, 300 px/s, spacing 183); dodge left/right | BoneHRepeat×2 | 5.97 (rw 0.43) | none |
| sans_bonestab1 | 241,226,406,391 | R then B (slams) | 9× [random wall d; 0.267 s; SansSlam d; 0.2 s; BoneStab d dist 25 warn 0.4 stay 0.333; 0.6 s] | Slam×9, Stab×9 | 9.6 | RND |
| sans_bonestab2 | same | same | Same with warn 0.3, stay 0.2, loop wait 0.433 | same | 8.1 | RND |
| sans_bonestab3 | same | same | Same with dist 29, warn 0.4, stay 0, loop wait 0.233 | same | 6.3 | RND |
| sans_randomblaster1 | 121,186,526,391 | R | 15 size-0 blasters every 0.533 s: random angle a, start = heart + (400cos a, 300sin a), end = heart + 200(cos a, sin a) clamped to [50,590]×[40,440], aimed at the heart; spin 0.467, blast 0.033 | GB×15 | 8.5 | RND + aim |
| sans_randomblaster2 | same | R | 12 size-1 blasters every 0.667 s, spin 0.667 | GB×12 | 8.4 | RND + aim |
| sans_multi1 | 133,251,508,391, then per sub-attack | B | 5 rounds: 0.4 s BlackScreen (clears hazards), then uniform one of 5 sub-attacks: (0) 4-bone floor clusters + tall bone from both sides 240 px/s; (1) blue-tall + white short + white tall from both sides; (2) 4 random gap pairs (gap 18, speeds 120–240); (3) 3 gap pairs 150 px/s; (4) long fast floor/ceiling trains 360 px/s from one random side | BoneV/Repeat | 7.3–11.5 (mean 9.5) | RND |
| sans_multi2 | menu box, then per sub | B/R | 5 rounds, 0.4 s flash, one of 4: (5) 2 static platforms + static floor spikes + 2 bones at 240 from a random side; (6) 4 size-1 blasters in + or × around the heart (no travel; spin 0.6/0.667, blast 0.267); (7) SineBones 16, ±20 spacing, 300 px/s, h 55; (8) offset floor/ceiling trains 6×120 px/s | mix | 8.7–11.9 (mean 10.3) | RND |
| sans_multi3 | 239,226,404,391 | B/R | 5 rounds, **0.133 s** flash, uniform one of all 9 sub-attacks (0–8 above) | mix | 6.4–10.1 (mean 8.2) | RND |
| sans_final | 241,226,406,391, then wide | R/B | (a) 4 random slam + stab (dist 29, warn 0.4, stay 0) + 2 BoneHRepeat; (b) slam left, slam right at 450, box stretches to x −10..650 (speed 900, then 30 to y 264..369), heart pinned at x=40 (MaxFall 0, gravity right, only Up/Down move); 44 sine-gap pairs + bone clusters at **900 px/s** (gap 34); (c) slam right at 330, box shrinks to R=410 at 540, stab from right (50); (d) 3 flash rounds of double stabs (dist 48, warn 0.6, stay 1) with slams; (e) **spiral: 122 size-0 blasters every 0.0667 s**, radius 150 around (320,306), angle −10°·gt, spin 0.5, blast 0; (f) **38 slams with SlamDamage ON** (35 of them ≥330 px/s, so damaging) (Max 750 → 480 at i 21 → 330 at i 33 → 240 → 60), random directions on odd i; wait 1.5 + 2.4 s | everything | 52.1 (rw 0.43) | RND + aim (GetHeartPos once) |
| sans_spare | 133,251,508,391 | B | Nothing; 0.3 s then end | none | 0.3 | none |

---

## Biggest uncertainties

1. **Custom Movement internals** [ENGINE, not traced in minified c2runtime.js]:
   - "Stop stepping(0)" is assumed to mean "return to pre-step position".
   - Behaviors are assumed to tick before events.
   - "Is moving" is assumed to be `dx≠0 || dy≠0`.
   - Rect overlap edge inclusivity is unknown. This affects ±1 px contact and resting-on-floor details.
2. **TiledBg hotspot** for the beam: (0,0.5) is stored in the XML, giving a beam centred on the skull axis. I believe C2 honours it, but this was not verified in the runtime.
3. **`int()`** on negative non-integers (floor vs truncate): ≤1 px.
4. **Frame-rate dependence**: everything assumes 60 Hz. At other rates, Gaster entry lerp, LeaveSpeed (+30 per tick), beam growth, and the 0.033 s damage gate all change slightly.
5. The pre-disabled `Pick overlapping point` conditions mean the effective damage hitbox is the 4×4 square. The readme itself says "Heart hitbox is probably not accurate" relative to Undertale.
