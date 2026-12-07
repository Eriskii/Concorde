#![allow(unused)]

// Real Sieve of Eratosthenes over a [u8; 4097] byte array.

const LIMIT: usize = 4096;

fn main() {
    let mut is_comp: [u8; 4097] = [0; 4097];
    let mut p: usize = 2;
    while p * p <= LIMIT {
        if is_comp[p] == 0 {
            let mut m = p * p;
            while m <= LIMIT {
                is_comp[m] = 1;
                m += p;
            }
        }
        p += 1;
    }

    let mut count: i64 = 0;
    let mut sum_first_100: i64 = 0;
    let mut largest: i64 = 0;
    let mut n: usize = 2;
    while n <= LIMIT {
        if is_comp[n] == 0 {
            if count < 100 {
                sum_first_100 += n as i64;
            }
            count += 1;
            largest = n as i64;
        }
        n += 1;
    }

    assert_eq!(count, 564);
    assert_eq!(sum_first_100, 24133);
    println!("primes <= 4096: {}", count);
    println!("sum first 100: {}", sum_first_100);
    println!("largest: {}", largest);
}
