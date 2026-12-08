import SwiftUI

enum WorkspaceTheme {
    static let background = Color(red: 0.035, green: 0.055, blue: 0.09)
    static let surface = Color(red: 0.075, green: 0.105, blue: 0.165)
    static let raised = Color(red: 0.115, green: 0.155, blue: 0.23)
    static let accent = Color(red: 0.42, green: 0.90, blue: 0.83)
    static let border = Color.white.opacity(0.08)
}

struct WorkspaceAction: View {
    let title: String
    let detail: String
    let icon: String

    var body: some View {
        HStack(spacing: 13) {
            Image(systemName: icon)
                .font(.system(size: 17, weight: .semibold))
                .foregroundStyle(WorkspaceTheme.accent)
                .frame(width: 42, height: 42)
                .background(WorkspaceTheme.raised, in: RoundedRectangle(cornerRadius: 13))
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
                Text(title).font(.headline).foregroundStyle(.primary)
                Text(detail).font(.subheadline).foregroundStyle(.secondary)
            }
            Spacer(minLength: 8)
            Image(systemName: "chevron.right")
                .font(.footnote.weight(.semibold))
                .foregroundStyle(.tertiary)
                .accessibilityHidden(true)
        }
        .multilineTextAlignment(.leading)
        .padding(13)
        .background(WorkspaceTheme.surface, in: RoundedRectangle(cornerRadius: 19))
        .overlay {
            RoundedRectangle(cornerRadius: 19).strokeBorder(WorkspaceTheme.border)
        }
        .contentShape(RoundedRectangle(cornerRadius: 19))
    }
}

struct WorkspacePrimaryButton: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        PrimaryLabel(label: configuration.label, pressed: configuration.isPressed)
    }

    private struct PrimaryLabel<Label: View>: View {
        @Environment(\.isEnabled) private var isEnabled
        let label: Label
        let pressed: Bool

        var body: some View {
            label
                .font(.headline)
                .multilineTextAlignment(.center)
                .frame(maxWidth: .infinity, minHeight: 48)
                .padding(.horizontal, 12)
                .foregroundStyle(isEnabled ? Color.black : Color.secondary)
                .background(isEnabled ? WorkspaceTheme.accent.opacity(pressed ? 0.78 : 1) : WorkspaceTheme.raised,
                            in: RoundedRectangle(cornerRadius: 15))
        }
    }
}

extension View {
    func workspacePanel() -> some View {
        padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(WorkspaceTheme.surface, in: RoundedRectangle(cornerRadius: 22))
            .overlay {
                RoundedRectangle(cornerRadius: 22)
                    .strokeBorder(WorkspaceTheme.border)
                    .allowsHitTesting(false)
            }
    }
}
