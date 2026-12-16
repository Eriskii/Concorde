use const_oid::ObjectIdentifier;
use der::{
    asn1::{OctetString, Utf8StringRef},
    Decode, Encode,
};

const OID_SHA256: ObjectIdentifier = ObjectIdentifier::new_unwrap("2.16.840.1.101.3.4.2.1");

fn main() {
    // 1. const-oid parse + roundtrip
    let parsed: ObjectIdentifier = "1.2.840.113549.1.1.11".parse().expect("oid parse");
    println!("oids={OID_SHA256},{parsed}");

    // 2. DER encode & decode OID, OctetString, Utf8StringRef
    let oid_der = OID_SHA256.to_der().expect("oid der");
    let oid_dec = ObjectIdentifier::from_der(&oid_der).expect("oid dec");
    assert_eq!(oid_dec, OID_SHA256);

    let payload = OctetString::new(&[0xde, 0xad, 0xbe, 0xef, 0x01, 0x02, 0x03][..]).expect("oct");
    let oct_der = payload.to_der().expect("oct der");
    let oct_dec = OctetString::from_der(&oct_der).expect("oct dec");
    assert_eq!(oct_dec.as_bytes(), payload.as_bytes());

    let label = Utf8StringRef::new("Concorde-DER").expect("utf8");
    let label_der = label.to_der().expect("label der");
    let label_dec = Utf8StringRef::from_der(&label_der).expect("label dec");
    assert_eq!(label_dec.as_str(), "Concorde-DER");

    // 3. PEM RFC 7468 encode & decode the DER blob
    let mut combined = Vec::new();
    combined.extend_from_slice(&oid_der);
    combined.extend_from_slice(&oct_der);
    combined.extend_from_slice(&label_der);

    let pem = pem_rfc7468::encode_string("CONCORDE RECORD", pem_rfc7468::LineEnding::LF, &combined)
        .expect("pem encode");
    let (pem_label, pem_bytes) = pem_rfc7468::decode_vec(pem.as_bytes()).expect("pem decode");
    assert_eq!(pem_label, "CONCORDE RECORD");
    assert_eq!(pem_bytes, combined);
    println!("der_total={} pem_len={} label={pem_label}", combined.len(), pem.len());
}
