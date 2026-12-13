// A field whose type is a type alias of an array whose length names a const (sha2's `state: consts::State512` with
// `type State512 = [u64; STATE_LEN]`): "array lengths of field state do not match its type".
// A field whose type is a type alias of an array whose length names a const (sha2's `state: consts::State512`).
mod consts {
    pub const STATE_LEN: usize = 8;
    pub type State512 = [u64; STATE_LEN];
    pub type State256 = [u32; STATE_LEN / 2];
    pub type Pair = (State256, [u8; STATE_LEN]);
    pub const H512: State512 = [1, 2, 3, 4, 5, 6, 7, 8];
}
#[derive(Clone, Debug)]
pub struct Core {
    state: consts::State512,
    small: consts::State256,
    pair: consts::Pair,
    block_len: u128,
}
fn main() {
    let mut c = Core { state: consts::H512, small: [9; 4], pair: ([1; 4], [2; 8]), block_len: 3 };
    c.state[7] += 10;
    let d = c.clone();
    println!("{:?} {} {}", d, std::mem::size_of::<Core>(), d.state.iter().sum::<u64>());
}
