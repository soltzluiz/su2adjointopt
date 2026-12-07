export SU2_RUN=/home/user/su2_install/bin
export PATH=$SU2_RUN:$PATH
export OMPI_MCA_osc=pt2pt  # OpenMPI 4.1 em container: MPI_Win_create falha com rdma/ucx/sm
