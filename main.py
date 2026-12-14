"""Exact minimum vertex cover for batches of small undirected graphs.

The cover size is N minus the size of a maximum independent set (MIS).
The MIS is found by branch and bound over Python-int bitmasks:

* reductions, applied until none fires: a vertex of degree at most 1 is
  taken into the independent set; a degree-2 vertex whose neighbours are
  adjacent is taken, otherwise its neighbours are folded into one vertex
  (alpha grows by exactly one); a degree-3 vertex whose neighbours form
  a clique is taken;
* otherwise branch on a vertex of maximum degree, trying the branch that
  excludes it first (it usually holds the optimum, so the incumbent gets
  strong early);
* pruning by a greedy clique-cover bound: an independent set takes at
  most one vertex from each clique of a partition of the remaining
  vertices into cliques.  The bound is only computed when it has a
  realistic chance to prune (small gap to the incumbent, or a dense
  remaining graph where cliques are large and the cover is cheap).

Input is the only file in /input (``<id>.in``); answers go to
``/output/<id>.out``, one integer per line.  Standard input is closed
and standard output is not read in grading, so neither is used.
"""

import os

BITS = tuple(1 << i for i in range(40))


def alpha(adj, full):
    """Size of a maximum independent set of the graph given by bitmasks."""
    best = 0
    bc = int.bit_count

    def rec(adj, mask, cur, owned):
        # owned: this call may mutate adj in place (folding) because no
        # sibling branch shares it.  Children always start unowned.
        nonlocal best
        while True:
            if not mask:
                if cur > best:
                    best = cur
                return
            pc = bc(mask)
            if cur + pc <= best:
                return
            m = mask
            bv = -1
            bd = -1
            leaf = -1
            two = -1
            two_nb = 0
            three = -1
            three_nb = 0
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                m ^= lsb
                nb = adj[v] & mask
                d = bc(nb)
                if d <= 1:
                    leaf = v
                    break
                if d == 2:
                    if two < 0:
                        two = v
                        two_nb = nb
                elif d == 3 and three < 0:
                    three = v
                    three_nb = nb
                if d > bd:
                    bd = d
                    bv = v
            if leaf >= 0:
                # Take the leaf (or isolated vertex); its neighbour goes.
                cur += 1
                mask &= ~(BITS[leaf] | adj[leaf])
                continue
            if two >= 0:
                a = (two_nb & -two_nb).bit_length() - 1
                b = (two_nb ^ BITS[a]).bit_length() - 1
                if (adj[a] >> b) & 1:
                    # Neighbours adjacent: taking the vertex is optimal.
                    cur += 1
                    mask &= ~(BITS[two] | two_nb)
                    continue
                # Fold: replace {two, a, b} by one vertex (reusing the
                # slot of `two`) joined to every neighbour of a or b.
                # alpha(original) == alpha(folded) + 1.
                if not owned:
                    adj = adj[:]
                    owned = True
                rest = mask & ~(BITS[two] | two_nb)
                new_nb = (adj[a] | adj[b]) & rest
                mm = new_nb
                while mm:
                    lsb = mm & -mm
                    w = lsb.bit_length() - 1
                    mm ^= lsb
                    adj[w] = (adj[w] & ~two_nb) | BITS[two]
                adj[two] = new_nb
                mask = rest | BITS[two]
                cur += 1
                continue
            if three >= 0:
                a = (three_nb & -three_nb).bit_length() - 1
                rest_nb = three_nb ^ BITS[a]
                b = (rest_nb & -rest_nb).bit_length() - 1
                if bc(adj[a] & three_nb) == 2 and bc(adj[b] & three_nb) == 2:
                    # Neighbours form a clique: taking the vertex is
                    # at least as good as taking any one neighbour.
                    cur += 1
                    mask &= ~(BITS[three] | three_nb)
                    continue
            break

        # Greedy clique-cover bound on the remaining graph.
        if pc - (best - cur) <= 14 or bd + bd >= pc:
            bound = 0
            m = mask
            limit = best - cur
            while m:
                bound += 1
                if bound > limit:
                    break
                lsb = m & -m
                v = lsb.bit_length() - 1
                m ^= lsb
                cand = m & adj[v]
                while cand:
                    lsb = cand & -cand
                    u = lsb.bit_length() - 1
                    m ^= lsb
                    cand &= adj[u]
            else:
                if bound <= limit:
                    return

        bit = BITS[bv]
        rec(adj, mask & ~bit, cur, False)
        rec(adj, mask & ~(bit | adj[bv]), cur + 1, False)

    rec(adj, full, 0, False)
    return best


def main():
    name = os.listdir('/input')[0]
    with open('/input/' + name, 'rb') as fh:
        data = fh.read()
    it = map(int, data.split())
    t = next(it)
    out = []
    for _ in range(t):
        n = next(it)
        m = next(it)
        adj = [0] * n
        for _ in range(m):
            u = next(it)
            v = next(it)
            adj[u] |= BITS[v]
            adj[v] |= BITS[u]
        if m == 0:
            out.append('0')
        else:
            out.append(str(n - alpha(adj, (1 << n) - 1)))
    out_name = name[:-3] + '.out' if name.endswith('.in') else name + '.out'
    path = '/output/' + out_name
    with open(path, 'w') as fh:
        fh.write('\n'.join(out))
        fh.write('\n')
    os.chmod(path, 0o644)


if __name__ == '__main__':
    main()
