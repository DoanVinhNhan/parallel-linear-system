"""Small mathematical checks for the proposed designs, not solver/GPU tests."""
from fractions import Fraction
import math
import random


def reduce_group(values, B):
    v = list(values)
    assert len(v) == B
    stride = B // 2
    while stride:
        for t in range(stride):
            v[t] = v[t] + v[t + stride]
        stride //= 2
    return v[0]


def pairwise_dot(a, b, B):
    if len(a) != len(b):
        raise ValueError('length mismatch')
    if not a:
        return 0.0
    assert B > 0 and B & (B-1) == 0
    n = len(a)
    def product(i):
        return a[i] * b[i] if i < n else 0.0
    current = [reduce_group([product(s+t)+product(s+t+B) for t in range(B)], B)
               for s in range(0, n, 2*B)]
    while len(current) > 1:
        m = len(current)
        def value(i):
            return current[i] if i < m else 0.0
        current = [reduce_group([value(s+t)+value(s+t+B) for t in range(B)], B)
                   for s in range(0, m, 2*B)]
    return current[0]


def exact_dot(a, b):
    return sum((Fraction(x)*Fraction(y) for x,y in zip(a,b)), Fraction(0))


def check_dot():
    rng = random.Random(20261214)
    checks = 0
    for B in (2, 4, 8, 16, 32, 64, 128):
        cases = [([], []), ([3.], [-2.]), ([1.,2.,3.],[4.,-5.,6.]),
                 ([1.,2.,3.],[0.,0.,0.]), ([1.,1.],[1.,-1.]),
                 ([float(2**53),1.,-float(2**53)],[1.]*3)]
        for n in (2*B-1, 2*B, 2*B+1, (2*B)**2+1):
            cases.append(([1.]*n,[1.]*n))
        for n in (7, 33, 257):
            cases.append(([rng.uniform(-1,1) for _ in range(n)],
                          [rng.uniform(-1,1) for _ in range(n)]))
        for a,b in cases:
            n = len(a)
            result = Fraction(pairwise_dot(a,b,B))
            ref = exact_dot(a,b)
            M = sum((abs(Fraction(x)*Fraction(y)) for x,y in zip(a,b)), Fraction(0))
            if n == 0:
                assert result == ref == 0
            else:
                m, launches = n, 0
                while m > 1 or launches == 0:
                    m = (m+2*B-1)//(2*B)
                    launches += 1
                d = 1+launches*(2*B).bit_length()-launches
                u = Fraction(1,2**53)
                gamma = d*u/(1-d*u)
                assert abs(result-ref) <= gamma*M, (B,n,result,ref)
            checks += 1
    print(f'A1: {checks} serial simulations of CUDA-style grouping passed the exact-oracle bound.')


def check_linear_examples():
    F = Fraction
    def mv(A,x):
        return [sum(a*b for a,b in zip(row,x)) for row in A]
    A = [[F(4),F(1)],[F(1),F(3)]]
    b = [F(6),F(7)]
    assert mv(A,[F(1),F(2)]) == b
    assert [b[i]/A[i][i] for i in range(2)] == [F(3,2),F(7,3)]
    p = b[:]
    w = mv(A,p)
    alpha = exact_dot(p,p)/exact_dot(p,w)
    x = [alpha*t for t in p]
    r = [bi-alpha*wi for bi,wi in zip(b,w)]
    assert alpha == F(17,75) and x == [F(34,25),F(119,75)] and r == [F(-77,75),F(66,75)]
    assert exact_dot(r,r)/exact_dot(p,p) == F(121,5625)
    A3 = [[F(1) if i==j else F(3,4) for j in range(3)] for i in range(3)]
    assert mv(A3,[F(1)]*3) == [F(5,2)]*3
    x = [F(0)]*3
    for k in range(1,9):
        x = [F(5,2)-sum(A3[i][j]*x[j] for j in range(3) if j!=i) for i in range(3)]
        assert x == [1-(-F(3,2))**k]*3
    assert mv([[F(4),F(1),F(1)],[F(1),F(4),F(1)],[F(1),F(1),F(4)]],[F(1),F(2),F(3)]) == [9,12,15]
    print('Linear examples: exact arithmetic identities for TC04, TC05, TC06 verified.')

if __name__ == '__main__':
    check_dot()
    check_linear_examples()
