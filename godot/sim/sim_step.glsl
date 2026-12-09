#[compute]
#version 450
// Un pas de simulation. Passe 0 : repousse de l'herbe (une invocation par case). Passe 1 : créatures (une par place).
// Mêmes règles que World.step() en Python : tailles fixes, masques, pas de tri. Squelette : constantes à reprendre de config.py.
layout(local_size_x = 256) in;

struct Creature { float x, y, ang, z, energy, hp, water, age, diet, fur, size, wing;
                  uint color, flags; int owner, species, flee_until; float flee_ang; };
struct Cell { float food, meat, dry, fire, temp, alt, fert; uint biome; };

layout(set = 0, binding = 0, std430) restrict buffer Creatures { Creature cr[]; };
layout(set = 0, binding = 1, std430) restrict buffer Brains { float brain[]; };
layout(set = 0, binding = 2, std430) restrict buffer Grid { Cell grid[]; };
layout(set = 0, binding = 3, std430) restrict buffer Counters { uint alive, births, deaths, pad; };

layout(push_constant, std430) uniform Params { uint n, ww, wh, step, pass_id, p0, p1, p2; } pc;   // 32 octets

const uint ALIVE = 1u, EGG = 2u;
const int NIN = 20, NHID = 16, NOUT = 3;
const int W1 = 0, WR = NIN * NHID, W2 = WR + NHID * NHID, HID = W2 + NHID * NOUT, BRAIN = HID + NHID;
const float MAX_TURN = 0.25, SPEED = 0.40, COST_BASE = 0.15, BITE = 0.25, FOOD_ENERGY = 30.0;
const float GROW_BASE = 0.002, PROBE_DIST = 5.0, PROBE_ANGLE = 0.7;

uint cell_at(float x, float y) {
    uint cx = uint(mod(x, float(pc.ww))), cy = uint(mod(y, float(pc.wh)));
    return cy * pc.ww + cx;
}

void regrow(uint c) {
    Cell g = grid[c];
    g.food += GROW_BASE * g.fert * (1.0 - 0.9 * g.dry) * (1.0 - g.food);
    g.dry *= 0.9985;
    grid[c] = g;
}

void creature(uint i) {
    Creature c = cr[i];
    if ((c.flags & ALIVE) == 0u || (c.flags & EGG) != 0u) return;
    uint b = i * uint(BRAIN);

    // 1) Capteurs : herbe sous les 3 antennes, énergie, cap, gènes. shortcut: ordre à aligner sur View.sensors()/World avant la parité
    float s[NIN];
    for (int k = 0; k < NIN; k++) s[k] = 0.0;
    for (int k = 0; k < 3; k++) {
        float a = c.ang + float(k - 1) * PROBE_ANGLE;
        s[k] = grid[cell_at(c.x + PROBE_DIST * cos(a), c.y + PROBE_DIST * sin(a))].food;
    }
    s[3] = c.energy / 100.0; s[4] = sin(c.ang); s[5] = cos(c.ang);
    s[6] = c.diet; s[7] = c.fur; s[8] = c.size; s[9] = 1.0;

    // 2) Réseau récurrent : h = tanh(W1·s + Wr·hid), sortie = tanh(W2·h)
    float h[NHID];
    for (int j = 0; j < NHID; j++) {
        float acc = 0.0;
        for (int k = 0; k < NIN; k++) acc += brain[b + uint(W1 + k * NHID + j)] * s[k];
        for (int k = 0; k < NHID; k++) acc += brain[b + uint(WR + k * NHID + j)] * brain[b + uint(HID + k)];
        h[j] = tanh(acc);
    }
    for (int j = 0; j < NHID; j++) brain[b + uint(HID + j)] = h[j];
    float o[NOUT];
    for (int j = 0; j < NOUT; j++) {
        float acc = 0.0;
        for (int k = 0; k < NHID; k++) acc += brain[b + uint(W2 + k * NOUT + j)] * h[k];
        o[j] = tanh(acc);
    }

    // 3) Mouvement (fuite imposée tant que flee_until n'est pas passé), puis énergie
    float thrust = clamp(o[1], 0.0, 1.0);
    c.ang = (int(pc.step) < c.flee_until) ? c.flee_ang : c.ang + o[0] * MAX_TURN;
    if (int(pc.step) < c.flee_until) thrust = 1.0;
    c.x = mod(c.x + cos(c.ang) * SPEED * thrust, float(pc.ww));
    c.y = mod(c.y + sin(c.ang) * SPEED * thrust, float(pc.wh));
    // shortcut: deux créatures sur la même case mangent la même herbe (course sans atomique) ; passer en entiers + atomicAdd si l'écart se voit
    uint g = cell_at(c.x, c.y);
    float bite = min(grid[g].food, BITE * (1.0 - c.diet));
    grid[g].food -= bite;
    c.energy += bite * FOOD_ENERGY - COST_BASE * (0.5 + thrust);
    c.age += 1.0;

    // 4) Mort ou décompte
    if (c.energy <= 0.0) { c.flags &= ~ALIVE; atomicAdd(deaths, 1u); }
    else atomicAdd(alive, 1u);
    cr[i] = c;
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (pc.pass_id == 0u) { if (i < pc.ww * pc.wh) regrow(i); }
    else if (i < pc.n) creature(i);
}
