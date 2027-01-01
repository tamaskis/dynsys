/// Argument that prevents a method from being called outside of this crate.
///
/// The methods of a public trait cannot be private, so other crates can always see them. Requiring
/// a value of this type as an argument means that they still cannot call them, since they have no
/// way to get one: this has to be public (because it is part of the signature of public methods),
/// but it is in a private module and is not re-exported.
///
/// # Note
///
/// Do not implement [`Default`] (or any other public trait or function that returns this type).
/// The type does not have to be named to call `Default::default()`, so that would let other crates
/// construct it.
pub struct Token;
