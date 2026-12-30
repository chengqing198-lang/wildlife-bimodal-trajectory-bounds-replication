from replication import checksum, tables, drift, artwork, check, R, t1, t2
from pathlib import Path
from tempfile import TemporaryDirectory

def main():
    files=checksum()
    with TemporaryDirectory() as tmp:
        one,two=tables(Path(tmp))
        for f in (t1,t2):
            check((Path(tmp)/f).read_bytes()==(R/'tables'/f).read_bytes(),f)
    print(f'REPLICATION_PASS | sha256_files={files} | aerial_choices={one[1][3]} | african_cpu_units={one[-1][2]} | african_gpu_choices={two[-1][2]} | drift={drift()}/245 | vector_figures={artwork()}')

if __name__=='__main__':main()

