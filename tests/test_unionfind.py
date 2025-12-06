from src.unionfind import UnionFind

def test_unionfind_basic():
    uf = UnionFind(10)
    assert uf.count == 10
    assert uf.find(0) == 0
    uf.union(0,1)
    assert uf.find(1) == uf.find(0)
    uf.union(2,3)
    uf.union(0,2)
    assert uf.count == 7