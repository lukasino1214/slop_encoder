#pragma once

// slop_encoder: the basic types of the interface. Short names for the fixed-width integers and floats, and two small
// containers, slop::array (a fixed-size array) and slop::span (a view of contiguous elements), so that the public
// headers need no standard header but <cstddef> and <cstdint>.

#include <cstddef>
#include <cstdint>

namespace slop {
    using u8 = std::uint8_t;
    using u16 = std::uint16_t;
    using u32 = std::uint32_t;
    using u64 = std::uint64_t;
    using i8 = std::int8_t;
    using i16 = std::int16_t;
    using i32 = std::int32_t;
    using i64 = std::int64_t;
    using f32 = float;
    using f64 = double;
    using usize = std::size_t;

    // A fixed-size array: an aggregate, so it takes brace initialisation ({1, 2, 1, 1}) and is a literal type.
    template<typename T, usize N>
    struct array {
        static_assert(N > 0, "slop::array needs at least one element");

        T elements[N];  // NOLINT(cppcoreguidelines-avoid-c-arrays)

        [[nodiscard]] static constexpr auto size() noexcept -> usize { return N; }
        [[nodiscard]] constexpr auto data() noexcept -> T* { return elements; }
        [[nodiscard]] constexpr auto data() const noexcept -> const T* { return elements; }
        [[nodiscard]] constexpr auto operator[](usize i) noexcept -> T& { return elements[i]; }
        [[nodiscard]] constexpr auto operator[](usize i) const noexcept -> const T& { return elements[i]; }
        [[nodiscard]] constexpr auto front() noexcept -> T& { return elements[0]; }
        [[nodiscard]] constexpr auto front() const noexcept -> const T& { return elements[0]; }
        [[nodiscard]] constexpr auto back() noexcept -> T& { return elements[N - 1]; }
        [[nodiscard]] constexpr auto back() const noexcept -> const T& { return elements[N - 1]; }
        [[nodiscard]] constexpr auto begin() noexcept -> T* { return elements; }
        [[nodiscard]] constexpr auto begin() const noexcept -> const T* { return elements; }
        [[nodiscard]] constexpr auto end() noexcept -> T* { return elements + N; }
        [[nodiscard]] constexpr auto end() const noexcept -> const T* { return elements + N; }

        friend constexpr auto operator==(const array& a, const array& b) noexcept -> bool {
            for(usize i = 0; i < N; ++i) {
                if(!(a.elements[i] == b.elements[i])) { return false; }
            }
            return true;
        }
    };

    template<typename T, typename... U>
    array(T, U...) -> array<T, 1 + sizeof...(U)>;

    // A view of contiguous elements it does not own: a pointer and a count. It converts from a C array and from anything
    // with data() and size() whose data() converts to T* (std::vector, std::span, std::array, slop::array, std::string
    // for const char), and span<T> converts to span<const T>. A std::span takes a slop::span variable (not a temporary,
    // which would need <ranges>). Nothing is checked: indices and counts must be in range.
    template<typename T>
    class span {
    public:
        constexpr span() noexcept = default;
        constexpr span(T* data, usize size) noexcept : data_{data}, size_{size} {}

        template<usize N>
        constexpr span(T (&elements)[N]) noexcept : data_{elements}, size_{N} {}  // NOLINT(google-explicit-constructor, cppcoreguidelines-avoid-c-arrays)

        template<typename C>
            requires requires(C&& c, void (*accept)(T*)) {
                accept(c.data());
                static_cast<usize>(c.size());
            }
        constexpr span(C&& container) noexcept  // NOLINT(google-explicit-constructor, bugprone-forwarding-reference-overload, cppcoreguidelines-missing-std-forward)
            : data_{container.data()}, size_{static_cast<usize>(container.size())} {}

        [[nodiscard]] constexpr auto data() const noexcept -> T* { return data_; }
        [[nodiscard]] constexpr auto size() const noexcept -> usize { return size_; }
        [[nodiscard]] constexpr auto size_bytes() const noexcept -> usize { return size_ * sizeof(T); }
        [[nodiscard]] constexpr auto empty() const noexcept -> bool { return size_ == 0; }
        [[nodiscard]] constexpr auto operator[](usize i) const noexcept -> T& { return data_[i]; }
        [[nodiscard]] constexpr auto begin() const noexcept -> T* { return data_; }
        [[nodiscard]] constexpr auto end() const noexcept -> T* { return data_ + size_; }

        // The first or last count elements.
        [[nodiscard]] constexpr auto first(usize count) const noexcept -> span { return {data_, count}; }
        [[nodiscard]] constexpr auto last(usize count) const noexcept -> span { return {data_ + (size_ - count), count}; }
        // The elements from offset on, or count of them.
        [[nodiscard]] constexpr auto subspan(usize offset) const noexcept -> span { return {data_ + offset, size_ - offset}; }
        [[nodiscard]] constexpr auto subspan(usize offset, usize count) const noexcept -> span { return {data_ + offset, count}; }

    private:
        T* data_ = nullptr;
        usize size_ = 0;
    };
}
