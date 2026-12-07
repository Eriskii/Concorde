#![allow(unused)]

// Real in-place Quicksort over `&mut [i64]` slices with deterministic LCG PRNG.

fn swap(arr: &mut [i64], i: usize, j: usize) {
    let tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
}

fn partition(arr: &mut [i64], lo: i64, hi: i64) -> i64 {
    let pivot = arr[hi as usize];
    let mut i = lo;
    let mut j = lo;
    while j < hi {
        if arr[j as usize] <= pivot {
            swap(arr, i as usize, j as usize);
            i += 1;
        }
        j += 1;
    }
    swap(arr, i as usize, hi as usize);
    i
}

fn quicksort(arr: &mut [i64], lo: i64, hi: i64) {
    if lo < hi {
        let p = partition(arr, lo, hi);
        if p > 0 {
            quicksort(arr, lo, p - 1);
        }
        quicksort(arr, p + 1, hi);
    }
}

fn main() {
    let mut data: [i64; 256] = [0; 256];
    let mut state: i64 = 123456789;
    let mut i: usize = 0;
    while i < 256 {
        state = (state * 1103515245 + 12345) & 0x7FFF_FFFF;
        data[i] = (state % 10000) - 5000;
        i += 1;
    }

    quicksort(&mut data, 0, 255);

    // Verify sorted order & compute weighted checksum
    let mut checksum: i64 = 0;
    let mut k: usize = 0;
    while k < 256 {
        if k > 0 {
            assert!(data[k - 1] <= data[k]);
        }
        checksum = (checksum * 31 + data[k]) & 0x7FFF_FFFF;
        k += 1;
    }

    println!("sorted[0] = {}", data[0]);
    println!("sorted[127] = {}", data[127]);
    println!("sorted[255] = {}", data[255]);
    println!("checksum = {}", checksum);
}
