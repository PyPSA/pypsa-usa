# 134 node network, egs_conus_z134_nz2050_q12_260908
snakemake --cluster "sbatch -A {cluster.account} --mail-type ALL --mail-user {cluster.email} -p {cluster.partition} -o {cluster.output} -e {cluster.error} -c {threads} --mem {resources.mem_mb} --time {cluster.walltime}" \
    --cluster-config config/260908_config/config.cluster.yaml \
    --jobs 40 --latency-wait 60 --rerun-incomplete \
    --configfile config/260908_config/config.egs_conus_z134_nz2050_q12_260908.yaml \
    --set-resources add_electricity:mem_mb=200000
