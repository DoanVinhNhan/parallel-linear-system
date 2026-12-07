# SuiteSparse data attribution

The source matrices in this directory come from the
[SuiteSparse Matrix Collection](https://sparse.tamu.edu/about). The collection
states that its matrices are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Please cite:

- Timothy A. Davis and Yifan Hu, “The University of Florida Sparse Matrix
  Collection,” *ACM Transactions on Mathematical Software*, 38(1), 2011,
  <https://doi.org/10.1145/2049662.2049663>.
- Scott P. Kolodziej et al., “The SuiteSparse Matrix Collection Website
  Interface,” *Journal of Open Source Software*, 4(35), 2019,
  <https://doi.org/10.21105/joss.01244>.

The original compressed Matrix Market archives are preserved in `raw/`. Each
normalized bundle records the source page, source archive checksum, source
member name and any modification in `metadata.json`.

The variants whose identifiers contain `principal` are modified works: they
are leading principal submatrices of `Norris/fv1`, have new names, and are
documented as such. Other normalized matrices retain their numeric matrix
entries; only the storage representation and, where necessary, the
right-hand side are changed.
