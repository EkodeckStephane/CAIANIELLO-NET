# CAIANIELLO-NET v1.0 — exact reference profile
Eight rounds is the primary evaluated configuration; 1–24 round checkpoints are supported.

## Representation and key schedule
Input M and K: exactly 64 bytes each; output: 32 bytes. Bytes and bit positions are in big-endian order (MSB first). A rotation by j is v'[i]=v[(i-j) mod n]; a permutation p uses v'[i]=v[p[i]]. XOR operates componentwise. All neuron inputs are binary and mapped to bipolar values 2x−1. No floating-point operations enter the transform.

Split K into eight unsigned 64-bit big-endian words. Define mask B=2^64−1. Generate a fixed permutation S of 0..255 by Fisher–Yates from seed 0x9E3779B97F4A7C15: at i=255 down to 1, advance s=(6364136223846793005*s+1442695040888963407) mod 2^64, swap S[i] and S[(s>>33) mod (i+1)]. For state (a,b,c,d,e,f,g,h), define t=b XOR c XOR ((d<<7)&B) XOR (e>>3) XOR ((f+g)&B) XOR h. Replace the lowest byte of t by S[t&255] to obtain t'. Transition to (t',a,b,c,d,e,f,g). Discard 30 initial transitions. Each subsequent word advances once and XORs all eight words of the resulting state. The inverse recovers t using S inverse, then h via the same XOR relation. This proves transition invertibility, not pseudorandomness or injectivity of the observed word sequence or of the derived parameters. Modulo-based Fisher–Yates is deterministic, not proven uniform.

Consume words in exactly this order (including generation of all 24 rounds even for an 8-round evaluation):
1. 256×6 words, row-major: low bit 1 gives +1, otherwise −1. Order of weights: four own delays, left neighbor, right neighbor.
2. Generate permutation of 256 elements using descending Fisher–Yates and word mod (i+1). Bias i is base_bias[perm[i]], base_bias=(-2 repeated 64, 0 repeated 128, +2 repeated 64).
3. 24 permutations p_r of 256 positions, in round order.
4. 24 permutations q_r of 256 positions, in round order.
5. 24×256 words, row-major: low bit is mask k_r[i].
Encoding used for schedule fingerprints is the concatenation of 1536 bytes (weight sign, 0 or 1), 256 bytes (bias+2), p and q as 24×256 bytes each, masks packed MSB-first (24×32 bytes). Fingerprint SHA-256 is a test harness operation, not part of F.

## Compression
A_0 || B_0=M XOR K; history H_0=(A_0,B_0,rot_7(A_0),rot_7(B_0)). At r=0..R−1, v[i]=B_r[p_r[i]], u=v XOR rot_1(v) XOR rot_7(v) XOR k_r. At each i in 0..255 compute y_i=1 iff 3(2u_i−1)+sum_{j=0}^3 w_{ij}(2H_j[i]−1)+w_{i4}(2H_0[(i−1) mod 256]−1)+w_{i5}(2H_0[(i+1) mod 256]−1)+b_i>0. Sum is odd, in [−11,11]; no tie or integer overflow. All 256 outputs are computed synchronously from old H. A_{r+1}=B_r; B_{r+1}=A_r XOR y[q_r]; H'=(y,H_0,H_1,H_2). At checkpoint R define W=A_R XOR B_R XOR M_L XOR M_R. F=L(W)=W XOR rot_168(W) XOR rot_248(W). History is reset for each message; no chaining, no variable-length or padding API. L is invertible: L^32=I in characteristic 2 since rotations to powers 32 are identities and 1+1+1=1 mod 2. The linear mixer is also invertible by p(1)=1 on a 256-bit cyclic space. This does not establish invertibility of the full augmented recurrence or cryptographic resistance.

## Known limitations
Key schedule is a deterministic experimental generator, with a historical public LCG-generated table and a state-word XOR output; it has no proven PRF/PRG security, no proof against equivalent schedules. Key-schedule sensitivity and output sensitivity must be measured separately. No external standardized primitive is invoked by the compression or key schedule; hashes used to verify artifacts or generate fixtures are outside the construction. The key, round count and initialization are explicit; do not claim a frozen cryptographic primitive.
