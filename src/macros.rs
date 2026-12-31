/// Implement a binary operator between two values of the same type for all combinations of owned
/// and borrowed operands.
///
/// # Arguments
///
/// * `type` - Type to implement the operator for.
/// * `trait` - Operator trait (e.g. `Add`).
/// * `method` - Name of the trait's method (e.g. `add`). A function with this name that takes both
///   operands by reference must be in scope.
/// * `param` - (Optional) Type parameter that `type` is generic over.
/// * `bound` - Trait bound on `param`. Required if `param` is specified.
macro_rules! impl_binary_operator {
    ($type:ty, $trait:ident, $method:ident $(, $param:ident: $bound:ident)?) => {
        impl$(<$param>)? $trait<&$type> for &$type
        $(where $param: $bound)?
        {
            type Output = $type;
            fn $method(self, rhs: &$type) -> $type {
                $method(self, rhs)
            }
        }
        impl$(<$param>)? $trait<$type> for &$type
        $(where $param: $bound)?
        {
            type Output = $type;
            fn $method(self, rhs: $type) -> $type {
                $method(self, &rhs)
            }
        }
        impl$(<$param>)? $trait<&$type> for $type
        $(where $param: $bound)?
        {
            type Output = Self;
            fn $method(self, rhs: &$type) -> Self {
                $method(&self, rhs)
            }
        }
        impl$(<$param>)? $trait<$type> for $type
        $(where $param: $bound)?
        {
            type Output = Self;
            fn $method(self, rhs: $type) -> Self {
                $method(&self, &rhs)
            }
        }
    };
}

/// Implement multiplication by a scalar (on either side) and negation for both owned and borrowed
/// operands.
///
/// # Arguments
///
/// * `type` - Type to implement the operators for.
/// * `scale` - Function that takes a reference to a value of this type and an `f64`, and returns
///   their product.
/// * `param` - (Optional) Type parameter that `type` is generic over.
/// * `bound` - Trait bound on `param`. Required if `param` is specified.
macro_rules! impl_scalar_operators {
    ($type:ty, $scale:ident $(, $param:ident: $bound:ident)?) => {
        // Value * scalar.
        impl$(<$param>)? Mul<f64> for &$type
        $(where $param: $bound)?
        {
            type Output = $type;
            fn mul(self, rhs: f64) -> $type {
                $scale(self, rhs)
            }
        }
        impl$(<$param>)? Mul<f64> for $type
        $(where $param: $bound)?
        {
            type Output = Self;
            fn mul(self, rhs: f64) -> Self {
                $scale(&self, rhs)
            }
        }

        // Scalar * value.
        impl$(<$param>)? Mul<&$type> for f64
        $(where $param: $bound)?
        {
            type Output = $type;
            fn mul(self, rhs: &$type) -> $type {
                $scale(rhs, self)
            }
        }
        impl$(<$param>)? Mul<$type> for f64
        $(where $param: $bound)?
        {
            type Output = $type;
            fn mul(self, rhs: $type) -> $type {
                $scale(&rhs, self)
            }
        }

        // -Value.
        impl$(<$param>)? Neg for &$type
        $(where $param: $bound)?
        {
            type Output = $type;
            fn neg(self) -> $type {
                $scale(self, -1.0)
            }
        }
        impl$(<$param>)? Neg for $type
        $(where $param: $bound)?
        {
            type Output = Self;
            fn neg(self) -> Self {
                $scale(&self, -1.0)
            }
        }
    };
}
