// The C++ part of program.rs: objects that are made before `main`, or at first use, and gone at the end.
extern "C" long write(int, const void *, unsigned long);

struct Object {
    const char *name;
    int value;
    Object(const char *n, int v) : name(n), value(v) {}
    ~Object() {
        write(1, "C++: gone: ", 11);
        write(1, name, 3);
        write(1, "\n", 1);
    }
};
static int made = 1;
static Object one("one", made++);
Object two("two", made++);

extern "C" int cc_objects() {
    static Object three("now", made++);
    return one.value * 100 + two.value * 10 + three.value;
}
