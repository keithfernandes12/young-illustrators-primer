/* Page scenery.
 *
 * The gateway does not call the illustration worker for books yet (KAN-42/KAN-136; `evaluate.py`
 * is a stub), so the reader used to show the child's unprocessed drawing six times over. A blind
 * review called that the weakest thing about the whole app, and it was right: the flow asks a
 * child to draw and then never pays it off.
 *
 * This is not a stand-in for that model and does not pretend to be one. Nothing here touches the
 * drawing itself — no restyling, no generation. It is staging: a backdrop built from flat shapes,
 * with the child's own artwork placed on top, exactly the way an animator lays a cel over a
 * painted background on a light table. Their line stays their line; what changes per page is the
 * world around it and where in that world they are.
 *
 * Each scene is written for a specific beat of the story in `fixtures/book.json`. When the real
 * illustrator lands it replaces `sceneFor()` wholesale and nothing else changes: the reader asks
 * for a backdrop and a placement, and does not care who drew them.
 */

/** Scene palette, pulled from the design tokens so the scenery belongs to the room. */
const read = (token) =>
  getComputedStyle(document.documentElement).getPropertyValue(token).trim();

function palette() {
  return {
    day: ["#cdeeff", "#eaf7ff"],
    dusk: ["#ffd7a8", "#ffeede"],
    /* Moonlit, not black. Every crayon is dark by design — they are tuned to clear 4.5:1 on
       the light table the child draws on — so a near-black night sky made their drawing
       disappear into it. Backdrops stay light enough for a dark line to read on them. */
    night: ["#6b79c4", "#b9c6ef"],
    hill: read("--crayon-leaf") || "#1f7a35",
    hillSoft: "#3fa05a",
    sun: read("--crayon-sun") || "#a85c05",
    glow: read("--glow") || "#ffc247",
    cloud: "#ffffff",
    moon: "#ffeec2",
  };
}

/* Anchored to the BOTTOM (xMidYMax): when the stage is shorter than the scene's 5:3 the crop
 * has to eat sky, never ground — a centred crop was cutting the hill and the pancakes off. */
const svg = (body, bg) =>
  `<svg class="scene" viewBox="0 0 400 240" preserveAspectRatio="xMidYMax slice" aria-hidden="true">
     <defs><linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
       <stop offset="0" stop-color="${bg[0]}"/><stop offset="1" stop-color="${bg[1]}"/>
     </linearGradient></defs>
     <rect width="400" height="240" fill="url(#sky)"/>${body}
   </svg>`;

const cloud = (x, y, s, fill) =>
  `<g transform="translate(${x} ${y}) scale(${s})" fill="${fill}" opacity="0.92">
     <ellipse cx="0" cy="0" rx="34" ry="17"/><ellipse cx="-22" cy="6" rx="22" ry="13"/>
     <ellipse cx="24" cy="6" rx="24" ry="14"/>
   </g>`;

const hill = (fill, lift = 0) =>
  `<path d="M-20 ${240 - lift} Q 110 ${150 - lift} 220 ${196 - lift} T 420 ${168 - lift} L420 240 Z" fill="${fill}"/>`;

const pancakes = (x, y, s, p) =>
  `<g transform="translate(${x} ${y}) scale(${s})">
     ${[0, 1, 2, 3].map((i) => `<ellipse cx="0" cy="${-i * 11}" rx="${40 - i * 2}" ry="9" fill="${p.sun}" stroke="#6d3a04" stroke-width="2"/>`).join("")}
     <ellipse cx="0" cy="-47" rx="11" ry="6" fill="${p.glow}"/>
   </g>`;

const star = (x, y, r, fill) =>
  `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" opacity="0.9"/>`;

const bird = (x, y, s, fill) =>
  `<g transform="translate(${x} ${y}) scale(${s})" fill="none" stroke="${fill}" stroke-width="4"
      stroke-linecap="round"><path d="M-14 0 Q -7 -9 0 0"/><path d="M0 0 Q 7 -9 14 0"/></g>`;

/**
 * The backdrop and the placement of the child's drawing for one page.
 *
 * `hero` is in percentages of the figure, so the placement holds at any size: `x`/`y` are the
 * centre of the drawing, `w` its width, `flip` whether it faces the other way.
 */
export function sceneFor(index, total) {
  const p = palette();
  const last = index === total - 1;

  // The night scene always closes the book, whatever length the parent asked for.
  if (last) {
    // The moon sits low and the stars near it, because a short stage crops sky from the top.
    return {
      backdrop: svg(
        `${star(70, 132, 2.5, "#fff8e2")}${star(148, 112, 2, "#fff8e2")}${star(236, 138, 2.5, "#fff8e2")}
         ${star(190, 104, 2, "#fff8e2")}${star(108, 92, 2, "#fff8e2")}
         <circle cx="322" cy="128" r="30" fill="${p.moon}"/>
         <circle cx="310" cy="118" r="25" fill="#9aa8dd"/>
         ${hill("#4c5f8f")}`,
        p.night,
      ),
      hero: { x: 46, y: 70, w: 34, flip: false },
      alt: "Your drawing, resting on a hill under the moon",
    };
  }

  const scenes = [
    {
      // "can fly up, up, up!" — high in a bright sky.
      backdrop: svg(
        `${cloud(90, 70, 1, p.cloud)}${cloud(300, 46, 0.8, p.cloud)}${cloud(210, 120, 0.6, p.cloud)}
         <circle cx="352" cy="36" r="24" fill="${p.glow}"/>${hill(p.hill, -40)}`,
        p.day,
      ),
      hero: { x: 50, y: 40, w: 38, flip: false },
      alt: "Your drawing, flying high in the sky",
    },
    {
      // "The sky is big and blue." — the drawing small, the sky enormous.
      backdrop: svg(
        `${cloud(120, 54, 1.4, p.cloud)}${cloud(320, 100, 1, p.cloud)}${hill(p.hillSoft, -60)}`,
        p.day,
      ),
      hero: { x: 68, y: 52, w: 24, flip: true },
      alt: "Your drawing, small against a big blue sky",
    },
    {
      // "sees a pancake on the hill" — the stack across the hill from them.
      backdrop: svg(
        `${cloud(70, 44, 0.8, p.cloud)}${hill(p.hill)}${pancakes(300, 196, 1, p)}`,
        p.day,
      ),
      hero: { x: 26, y: 70, w: 32, flip: false },
      alt: "Your drawing, looking at a stack of pancakes on the hill",
    },
    {
      // "It is an enormous pancake!" — the stack fills the frame.
      backdrop: svg(`${hill(p.hill, -10)}${pancakes(270, 230, 2.1, p)}`, p.dusk),
      hero: { x: 20, y: 72, w: 28, flip: false },
      alt: "Your drawing, beside an enormous stack of pancakes",
    },
    {
      // "will share it with the bird" — two of them, the stack between.
      backdrop: svg(
        `${bird(300, 70, 1.6, "#3b2a1a")}${hill(p.hill)}${pancakes(210, 198, 1.1, p)}`,
        p.dusk,
      ),
      hero: { x: 28, y: 68, w: 30, flip: false },
      alt: "Your drawing, sharing the pancakes with a bird",
    },
  ];

  return scenes[index % scenes.length];
}
